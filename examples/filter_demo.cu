/*
filter_demo.cu: loads real images or videos and runs a bank of ISR filters through convl2d, -saves each output as an image, -checks the output against an independent CPU calculation, -times everything

*/

#define STBI_NO_SIMD
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include "t_convl/convl2d.cuh"          // also brings in config.hpp, boundary.hpp, filter_bank.cuh
#include "t_convl/device_buffer.hpp"    // Stream, PitchedImage, Event

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/stat.h>                   
#include <cuda_runtime.h>


using namespace tiled_convolution;
namespace
{
    //direct for outputs already in pixel units(blur, sharpen) just clamp 0-255
    //abs for pixel units that can be negative(edges, LoG, laplacian) take magnitude and scale max to 255 to neg and pos edges both show
    //minmax for arbitrary units that can be negative, scale min to 0 and max to 255
    enum class Display {Direct, Abs, MinMax}; 
    
    struct DemoFilter
    {
        std::string name;
        int radius;
        std::vector<float> taps;
        Display display;
    };

    std::vector<float> gaussian(double sigma, int radius)
    {
        const int width = 2 * radius + 1;
        double sum = 0;
        std::vector<double> gauss(static_cast<std::size_t>(width) * width);

        for(int dy = -radius; dy <= radius; ++dy)
        {
            for(int dx = -radius; dx <= radius; ++dx)
            {
                const double val = std::exp(-(dx * dx + dy * dy) / (2 * sigma * sigma)); //2d gaussian func
                gauss[(dy + radius) * width + (dx + radius)] = val;
                sum += val;
            }
        }
        //kernel will be normalized by dividing every element by sum, so that all wights add up to 1; preserving the overall brightness of an image
        std::vector<float> taps(gauss.size());
        for(std::size_t i = 0; i < gauss.size(); ++i)
        {
            taps[i] = static_cast<float>(gauss[i] / sum);
        }
        return(taps);
    }

    //Laplacian of Gaussian(LoG) filter: zero sum so that flat regions give 0, negative center, positive ring
    //strong response(-/+) on blobs sigma * sqrt(2) in radius, demo displays |output| 
    std::vector<float> laplacian_of_gaussian(double sigma, int radius)
    {
        const int width = 2 * radius + 1;
        double mean = 0;
        std::vector<double> LofG(static_cast<std::size_t>(width) * width);

        for(int dy = -radius; dy <= radius; ++dy)
        {
            for(int dx = -radius; dx <= radius; ++dx)
            {
                const double q = (dx * dx + dy * dy) / (2 * sigma * sigma);
                const double val = (q - 1.0) * std::exp(-q); //2d LoG func
                LofG[(dy + radius) * width + (dx + radius)] = val;
                mean += val;
            }
        }
        mean /= static_cast<double>(LofG.size());
        std::vector<float> taps(LofG.size());
        for(std::size_t i = 0; i < LofG.size(); ++i)
        {
            taps[i] = static_cast<float>(LofG[i] - mean); //subtract mean to make sum 0
        }
        return(taps);
    }

    std::vector<float> box(int radius)
    {
        const int width = 2 * radius + 1;
        return std::vector<float>(static_cast<std::size_t>(width) * width, 1.0f/(width * width));
    }

    std::vector<DemoFilter> standard_bank()
    {
        std::vector<DemoFilter> filter;
        filter.push_back({"sobel_x", 1, {-1, 0, 1, -2, 0, 2, -1, 0, 1}, Display::Abs}); //fomrat is name, radiys, taps, display; from DemoFilter
        filter.push_back({"sobel_y", 1, {-1, -2, -1, 0, 0, 0, 1, 2, 1}, Display::Abs});
        filter.push_back({"laplacian", 1, {0, 1, 0, 1, -4, 1, 0, 1, 0}, Display::Abs});
        filter.push_back({"sharpen", 1, {0, -1, 0, -1, 5, -1, 0, -1, 0}, Display::Direct});
        filter.push_back({"gauss5_s1", 2, gaussian(1.0, 2), Display::Direct});
        filter.push_back({"box7", 3, box(3), Display::Direct});
        filter.push_back({"log13_s2", 6, laplacian_of_gaussian(2.0, 6), Display::Abs});
        filter.push_back({"gauss19_s3", 9, gaussian(3.0, 9), Display::Direct});

        return(filter);
    }

    DemoFilter matched_filter(const std::vector<std::uint8_t>&img, int width, int height, int c_x, int c_y, int radius)
    {
        if(radius < 1 || radius > max_filter_radius)
        {
            throw std::invalid_argument("matched_filter: radius must be within [1, " + std::to_string(max_filter_radius) + "]");
        }
        if(c_x - radius < 0 || c_y - radius < 0 || c_x + radius >= width || c_y + radius >= height)
        {
            throw std::invalid_argument("matched_filter: template patch does not fit inside image dimensions");
        }
        const int filter_w = 2 * radius + 1;
        std::vector<float> t(static_cast<std::size_t>(filter_w) * static_cast<std::size_t>(filter_w));

        double mean = 0;
        for(int dy = -radius; dy <= radius; ++dy)
        {
            for(int dx = -radius; dx <= radius; ++dx)
            {
                mean += img[static_cast<std::size_t>(c_y + dy) * width + (c_x + dx)];
            }
        }
        mean /= static_cast<double>(t.size());

        double energy = 0;
        for(int dy = -radius; dy <= radius; ++dy)
        {
            for(int dx = -radius; dx <= radius; ++dx)
            {
                const double v = img[static_cast<std::size_t>(c_y + dy) * width + (c_x + dx)] - mean;
                t[(dy + radius) * filter_w + (dx + radius)] = static_cast<float>(v);
                energy += v * v;
            }
        }

        if(energy == 0)
        {
            throw std::invalid_argument("matched_filter: template patch is completely flat; pick a patch with detail");
        }
        const float scale = static_cast<float>(1.0 / std::sqrt(energy));
        for(float &v : t) //
        {
            v *= scale;
        }    
        return {"matched_radius" + std::to_string(radius), radius, t, Display::MinMax};
    }

    //the independent CPU check
    int reflect101(int x, int n)
    {
        const int m = n - 1;
        return m - std::abs(m - std::abs(x));
    }

    double pixel(const std::vector<std::uint8_t> &img, int width, int height, int x, int y, BorderMode filter)
    {
        if(x >= 0 && x < width && y >= 0 && y < height)
        {
            return img[static_cast<std::size_t>(y) * width + x];
        }

        switch(filter)
        {
            case BorderMode::Zero:
                return 0.0;
            case BorderMode::Clamp:
                x = std::min(std::max(x, 0), width - 1);
                y = std::min(std::max(y, 0), height - 1);
                break;
            case BorderMode::Reflect101:
                x = reflect101(x, width);
                y = reflect101(y, height);
                break;
        }
        return img[static_cast<std::size_t>(y) * width + x];
    }

    struct CheckResult
    {
        double worst_rel = 0; // worst |gpu - cpu| / (sum|f| * 255)
        double tolerance = 0; // (taps + 2) * unit roundoff of fp32
        bool pass = true;
    };

    CheckResult check(const std::vector<std::uint8_t> &img, int width, int height, const DemoFilter &f, BorderMode filter, const std::vector<float> &gpu)
    {
        const int radius = f.radius;
        const int filter_w = 2 * radius + 1;
        double sum_abs = 0;
        
        for(float t : f.taps)
        {
            sum_abs += std::fabs(t);
        }
        const double scale = sum_abs * 255.0;

        std::mt19937 rng(12345u);
        std::uniform_int_distribution<int> ux(0, width - 1), uy(0, height - 1), edge(0, std::max(radius, 1));
        CheckResult res;
        const int samples = 20000;
        for(int i = 0; i < samples; ++i)
        {
            int x = ux(rng), y = uy(rng);
            if(i % 2 == 1)
            {
                if(i % 4 == 1)
                {
                    x = (rng() & 1) ? edge(rng) : width - 1 - edge(rng);
                } 
                else
                {
                    y = (rng() & 1) ? edge(rng) : height - 1 - edge(rng);
                }
                x = std::min(std::max(x, 0), width - 1);
                y = std::min(std::max(y, 0), height - 1);
            }
            double ref = 0;
            for(int dy = -radius; dy <= radius; ++dy)
            {
                for(int dx = -radius; dx <= radius; ++dx)
                {
                    ref += static_cast<double>(f.taps[(dy + radius) * filter_w + (dx + radius)]) * pixel(img, width, height, x + dx, y + dy, filter);

                }
            }
            const double got = gpu[static_cast<std::size_t>(y) * width + x];
            const double rel = std::isfinite(got) ? std::fabs(got - ref) / scale : INFINITY;
            res.worst_rel = std::max(res.worst_rel, rel);
        }
        res.tolerance = (static_cast<double>(f.taps.size()) + 2.0) * std::ldexp(1.0, -24);
        res.pass = res.worst_rel <= res.tolerance;
        return res;
    }

    // output images
    void make_dirs(const std::string &path)
    {
        for(std::size_t i = 1; i <= path.size(); ++i)
        {
            if(i == path.size() || path[i] == '/')
            {
                mkdir(path.substr(0, i).c_str(), 0755);
            }
        }
    }

    std::string stem(const std::string &path)
    {
        const std::size_t slash = path.find_last_of('/');
        std::string s = slash == std::string::npos ? path : path.substr(slash + 1);
        const std::size_t dot = s.find_last_of('.');
        return dot == std::string::npos ? s : s.substr(0, dot);
    }

    void save_png(const std::string& path, const std::vector<std::uint8_t>& px, int w, int h)
    {
        if (!stbi_write_png(path.c_str(), w, h, 1, px.data(), w))
            throw std::runtime_error("cannot write " + path);
    }

    // How an output maps to 0..255. Computed once (for video: from the first frame) and reused, so a
    // video's brightness scale does not jump from frame to frame.
    struct DisplayScale
    {
        Display d    = Display::Direct;
        float   lo   = 0;
        float   hi   = 0;
        float   amax = 0;
    };

    DisplayScale display_scale(const std::vector<float>& v, Display d)
    {
        DisplayScale s;
        s.d  = d;
        s.lo = s.hi = v[0];
        for (float x : v)
        {
            s.lo   = std::min(s.lo, x);
            s.hi   = std::max(s.hi, x);
            s.amax = std::max(s.amax, std::fabs(x));
        }
        return s;
    }

    void to_display(const std::vector<float>& v, const DisplayScale& s, std::vector<std::uint8_t>& px)
    {
        px.resize(v.size());
        for (std::size_t i = 0; i < v.size(); ++i)
        {
            float y = 0;
            switch (s.d)
            {
            case Display::Direct: y = v[i]; break;
            case Display::Abs:    y = s.amax > 0 ? std::fabs(v[i]) / s.amax * 255.0f : 0.0f; break;
            case Display::MinMax: y = s.hi > s.lo ? (v[i] - s.lo) / (s.hi - s.lo) * 255.0f : 0.0f; break;
            }
            px[i] = static_cast<std::uint8_t>(std::min(std::max(y + 0.5f, 0.0f), 255.0f));
        }
    }

    void save_output(const std::string& path, const std::vector<float>& v, int w, int h, Display d)
    {
        std::vector<std::uint8_t> px;
        to_display(v, display_scale(v, d), px);
        save_png(path, px, w, h);
    }

    // command line
    struct Args
    {
        std::vector<std::string> images;
        std::string              out    = "demo_out";
        BorderMode               border = BorderMode::Reflect101;
        int                      iters  = 50;
        bool                     raw    = false;
        int                      raw_w = 0, raw_h = 0;
        int                      frames = 0; // 0 = until the stream ends
        bool                     has_template = false;
        int                      tx = 0, ty = 0, tr = 0;
        std::string              video_out; // filter name for the side-by-side mp4 (video mode)
        int                      fps = 30;
    };

    int to_int(const std::string& s, const char* what)
    {
        std::size_t used = 0;
        int         v    = 0;
        try { v = std::stoi(s, &used); } catch (const std::exception&) { used = 0; }
        if (used == 0 || used != s.size())
            throw std::invalid_argument(std::string(what) + ": not an integer: '" + s + "'");
        return v;
    }

    Args parse(int argc, char** argv)
    {
        Args a;
        for (int i = 1; i < argc; ++i)
        {
            const std::string s = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument(s + " needs a value");
                return argv[++i];
            };
            if (s == "--out") a.out = next();
            else if (s == "--iters") a.iters = to_int(next(), "--iters");
            else if (s == "--frames") a.frames = to_int(next(), "--frames");
            else if (s == "--video-out") a.video_out = next();
            else if (s == "--fps") a.fps = to_int(next(), "--fps");
            else if (s == "--border")
            {
                const std::string b = next();
                if (b == "zero") a.border = BorderMode::Zero;
                else if (b == "clamp") a.border = BorderMode::Clamp;
                else if (b == "reflect101") a.border = BorderMode::Reflect101;
                else throw std::invalid_argument("--border: zero, clamp or reflect101, got '" + b + "'");
            }
            else if (s == "--raw")
            {
                const std::string v = next();
                const std::size_t x = v.find('x');
                if (x == std::string::npos) throw std::invalid_argument("--raw needs WIDTHxHEIGHT");
                a.raw   = true;
                a.raw_w = to_int(v.substr(0, x), "--raw width");
                a.raw_h = to_int(v.substr(x + 1), "--raw height");
            }
            else if (s == "--template")
            {
                const std::string v  = next();
                const std::size_t c1 = v.find(','), c2 = v.find(',', c1 + 1);
                if (c1 == std::string::npos || c2 == std::string::npos)
                    throw std::invalid_argument("--template needs X,Y,R");
                a.has_template = true;
                a.tx = to_int(v.substr(0, c1), "--template X");
                a.ty = to_int(v.substr(c1 + 1, c2 - c1 - 1), "--template Y");
                a.tr = to_int(v.substr(c2 + 1), "--template R");
            }
            else if (!s.empty() && s[0] == '-') throw std::invalid_argument("unknown option '" + s + "'");
            else a.images.push_back(s);
        }
        if (a.iters < 1) throw std::invalid_argument("--iters must be at least 1");
        if (a.raw == !a.images.empty())
            throw std::invalid_argument("give either image files or --raw WxH, not both and not neither");
        if (!a.video_out.empty() && !a.raw)
            throw std::invalid_argument("--video-out only applies to video mode (--raw WxH)");
        if (a.fps < 1)
            throw std::invalid_argument("--fps must be at least 1");
        return a;
    }

    ConvOptions options(BorderMode b)
    {
        ConvOptions o;
        o.border = b; // variant stays Auto: whatever the library would choose (halo on the 4060)
        return o;
    }

    double percentile(std::vector<double> v, double p)
    {
        std::sort(v.begin(), v.end());
        std::size_t rank = static_cast<std::size_t>(p / 100.0 * static_cast<double>(v.size()) + 0.999999);
        rank = std::min(std::max<std::size_t>(rank, 1), v.size());
        return v[rank - 1];
    }

    // ===========================================================================
    // Image mode
    // ===========================================================================
    int run_images(const Args& a)
    {
        Stream     stream;
        FilterBank bank;
        const cudaStream_t s = stream.get();
        bool       all_pass = true;

        for (const std::string& path : a.images)
        {
            int  w = 0, h = 0, channels = 0;
            unsigned char* data = stbi_load(path.c_str(), &w, &h, &channels, 1); // 1 = greyscale
            if (!data)
                throw std::runtime_error("cannot read " + path + ": " + stbi_failure_reason());
            std::vector<std::uint8_t> img(data, data + static_cast<std::size_t>(w) * h);
            stbi_image_free(data);

            const std::string dir = a.out + "/" + stem(path);
            make_dirs(dir);
            save_png(dir + "/input_grey.png", img, w, h);

            PitchedImage<std::uint8_t> in(w, h);
            PitchedImage<float>        out(w, h);
            in.upload(img, s);

            std::vector<DemoFilter> filters = standard_bank();
            if(a.has_template)
                filters.push_back(matched_filter(img, w, h, a.tx, a.ty, a.tr));

            std::printf("\n%s  (%dx%d, border %s)\n", path.c_str(), w, h, border_name(a.border));
            std::printf("  %-12s %6s %10s %12s %10s  %s\n", "filter", "size", "ms/frame", "worst err", "tolerance", "check");

            double total_ms = 0;
            for (const DemoFilter& f : filters)
            {
                bank.upload(0, Filter(f.name, f.radius, f.taps), s);
                const ConvOptions opt = options(a.border);
                auto run = [&] { convl2d(bank, 0, f.radius, in.const_view(), out.view(), s, opt); };

                for (int i = 0; i < 3; ++i) run(); // warm-up
                Event start, end;
                start.record(s);
                for (int i = 0; i < a.iters; ++i) run(); // back to back, as in a pipeline
                end.record(s);
                const double ms = Event::elapsed_ms(start, end) / a.iters;
                T_CONVL_CHECK_CUDA(cudaGetLastError());
                total_ms += ms;

                const std::vector<float> result = out.download(s);
                const CheckResult        c      = check(img, w, h, f, a.border, result);
                all_pass = all_pass && c.pass;
                save_output(dir + "/" + f.name + ".png", result, w, h, f.display);

                std::printf("  %-12s %3dx%-3d %9.3f %12.2e %10.2e  %s\n", f.name.c_str(), 2 * f.radius + 1,
                            2 * f.radius + 1, ms, c.worst_rel, c.tolerance, c.pass ? "PASS" : "FAIL");

                if (f.display == Display::MinMax) // matched filter: where does the response peak?
                {
                    const std::size_t peak = static_cast<std::size_t>(
                        std::max_element(result.begin(), result.end()) - result.begin());
                    std::printf("  %-12s peak at (%zu, %zu); template centre (%d, %d)\n", "", peak % w, peak / w,
                                a.tx, a.ty);
                }
            }
            std::printf("  %-12s %7s %9.3f ms for the whole bank (%.1f%% of a 33.3 ms frame)\n", "total", "",
                        total_ms, total_ms / 33.333 * 100.0);
            std::printf("  outputs in %s/\n", dir.c_str());
        }
        return all_pass ? 0 : 1;
    }

    // ===========================================================================
    // Video mode: the whole bank on every frame
    // ===========================================================================
    int run_video(const Args& a)
    {
        const int w = a.raw_w, h = a.raw_h;
        Stream     stream;
        FilterBank bank;
        const cudaStream_t s = stream.get();

        const std::vector<DemoFilter> filters = standard_bank(); // 8 filters, slots 0..7
        for (std::size_t i = 0; i < filters.size(); ++i)
            bank.upload(static_cast<int>(i), Filter(filters[i].name, filters[i].radius, filters[i].taps), s);

        PitchedImage<std::uint8_t>       in(w, h);
        std::vector<PitchedImage<float>> outs;
        for (std::size_t i = 0; i < filters.size(); ++i)
            outs.emplace_back(w, h);

        const std::string dir = a.out + "/video";
        make_dirs(dir);
        const ConvOptions opt = options(a.border);

        // Optional side-by-side video of one filter: input left, output right, piped to ffmpeg.
        int vid = -1;
        if (!a.video_out.empty())
        {
            std::string known;
            for (std::size_t i = 0; i < filters.size(); ++i)
            {
                if (filters[i].name == a.video_out)
                    vid = static_cast<int>(i);
                known += (known.empty() ? "" : ", ") + filters[i].name;
            }
            if (vid < 0)
                throw std::invalid_argument("--video-out: unknown filter '" + a.video_out + "' (known: " + known + ")");
            if (h % 2 != 0)
                throw std::invalid_argument("--video-out needs an even frame height (scale the input to an even size)");
        }
        const std::string video_path = dir + "/" + a.video_out + ".mp4";
        FILE*                     video_pipe = nullptr;
        DisplayScale              video_scale;
        std::vector<std::uint8_t> video_disp, video_sbs;

        std::vector<std::uint8_t> frame(static_cast<std::size_t>(w) * h);
        std::vector<double>       upload_ms, bank_ms;
        Event                     e0, e1, e2;
        bool                      first_pass = true;

        while (a.frames == 0 || static_cast<int>(bank_ms.size()) < a.frames)
        {
            if (std::fread(frame.data(), 1, frame.size(), stdin) != frame.size())
                break; // end of stream (or a partial last frame, which is dropped)

            e0.record(s);
            in.upload(frame, s);
            e1.record(s);
            for (std::size_t i = 0; i < filters.size(); ++i)
                convl2d(bank, static_cast<int>(i), filters[i].radius, in.const_view(), outs[i].view(), s, opt);
            e2.record(s);
            upload_ms.push_back(Event::elapsed_ms(e0, e1));
            bank_ms.push_back(Event::elapsed_ms(e1, e2));
            T_CONVL_CHECK_CUDA(cudaGetLastError());

            if (bank_ms.size() == 1) // first frame: save every output and check it
            {
                save_png(dir + "/frame0_input_grey.png", frame, w, h);
                for (std::size_t i = 0; i < filters.size(); ++i)
                {
                    const std::vector<float> result = outs[i].download(s);
                    const CheckResult        c      = check(frame, w, h, filters[i], a.border, result);
                    first_pass = first_pass && c.pass;
                    save_output(dir + "/frame0_" + filters[i].name + ".png", result, w, h, filters[i].display);
                    std::printf("frame 0  %-12s worst err %.2e (tolerance %.2e)  %s\n", filters[i].name.c_str(),
                                c.worst_rel, c.tolerance, c.pass ? "PASS" : "FAIL");
                }
            }

            if (vid >= 0) // after the timed section: this host work is not inside the e1..e2 timing
            {
                const std::vector<float> result = outs[vid].download(s);
                if (!video_pipe)
                {
                    video_scale = display_scale(result, filters[vid].display); // fixed from the first frame
                    const std::string cmd = "ffmpeg -loglevel error -y -f rawvideo -pix_fmt gray -s " +
                                            std::to_string(2 * w) + "x" + std::to_string(h) + " -r " +
                                            std::to_string(a.fps) +
                                            " -i - -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p '" +
                                            video_path + "'";
                    video_pipe = popen(cmd.c_str(), "w");
                    if (!video_pipe)
                        throw std::runtime_error("cannot start ffmpeg for --video-out");
                    video_sbs.resize(static_cast<std::size_t>(2 * w) * h);
                }
                to_display(result, video_scale, video_disp);
                for (int y = 0; y < h; ++y) // left half: the input frame; right half: the filter output
                {
                    const std::size_t src = static_cast<std::size_t>(y) * w;
                    const std::size_t dst = static_cast<std::size_t>(y) * 2 * w;
                    std::copy(frame.begin() + src, frame.begin() + src + w, video_sbs.begin() + dst);
                    std::copy(video_disp.begin() + src, video_disp.begin() + src + w, video_sbs.begin() + dst + w);
                }
                if (std::fwrite(video_sbs.data(), 1, video_sbs.size(), video_pipe) != video_sbs.size())
                    throw std::runtime_error("writing frames to ffmpeg failed");
            }
        }

        if (video_pipe)
        {
            const int rc = pclose(video_pipe);
            std::printf("video: %s %s\n", video_path.c_str(), rc == 0 ? "written" : "(ffmpeg reported an error)");
        }

        if (bank_ms.empty())
        {
            std::fprintf(stderr, "filter_demo: no complete %dx%d frame on stdin\n", w, h);
            return 1;
        }
        // Frame 0 includes the one-off first-launch cost; report it, but leave it out of the statistics.
        std::printf("\nframe 0 (first launch): bank %.3f ms\n", bank_ms[0]);
        if (bank_ms.size() > 1)
        {
            upload_ms.erase(upload_ms.begin());
            bank_ms.erase(bank_ms.begin());
        }
        const double med = percentile(bank_ms, 50), p99 = percentile(bank_ms, 99);
        std::printf("%zu frames %dx%d, border %s, %zu filters per frame\n", bank_ms.size(), w, h,
                    border_name(a.border), filters.size());
        std::printf("  filter bank:   median %.3f ms, p99 %.3f ms, max %.3f ms\n", med, p99,
                    *std::max_element(bank_ms.begin(), bank_ms.end()));
        std::printf("  frame upload:  median %.3f ms (pageable host memory)\n", percentile(upload_ms, 50));
        std::printf("  bank p99 = %.1f%% of a 33.3 ms frame budget\n", p99 / 33.333 * 100.0);
        std::printf("  frame 0 outputs in %s/\n", dir.c_str());
        return first_pass ? 0 : 1;
    } 
}

int main(int argc, char** argv)
{
    try
    {
        const Args a = parse(argc, argv);
        return a.raw ? run_video(a) : run_images(a);
    }
    catch (const std::invalid_argument& e)
    {
        std::fprintf(stderr, "filter_demo: %s\n\nusage:\n"
                             "  filter_demo IMAGE... [--out DIR] [--border zero|clamp|reflect101] [--iters N]"
                             " [--template X,Y,R]\n"
                             "  ffmpeg ... -vf format=gray -f rawvideo - | filter_demo --raw WxH [--out DIR]"
                             " [--border ...] [--frames N] [--video-out FILTER] [--fps N]\n",
                     e.what());
        return 2;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "filter_demo: %s\n", e.what());
        return 1;
    }
}
