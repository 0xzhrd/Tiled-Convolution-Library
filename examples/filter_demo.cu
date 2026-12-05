/*
filter_demo.cu: loads real images or videos and runs a bank of ISR filters through convl2d, -saves each output as an image, -checks the output against an independent CPU calculation, -times everything

*/

#include <cstdlib>
#include <cuda_runtime.h>
#include <algorithm>
#include <exception>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <random>
#include <cmath>

#include "t_convl/config.hpp"
#include "t_convl/convl2d.cuh"
#include "t_convl/device_buffer.hpp"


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
        filter.push_back({"log13_s2", 6, log_filter(2.0, 6), Display::Abs});
        filter.push_back({"gauss19_s3", 9, gaussian(3.0, 9), Display::Direct});

        return(filter);
    }

    DemoFilter matched_filter(const std::vector<std::uint8_t>&img, int width, int height, int c_x, int c_y, int radius)
    {
        if(radius < 1 || radius > max_filter_radius)
        {
            std::invalid_argument("matched_filter: radius must be within [1, " + std::to_string(max_filter_radius) + "]");
        }
        if(c_x - radius < 0 || c_y - radius < 0 || c_x + radius >= width || c_y + radius >= height)
        {
            throw std::invalid_argument("matched_filter: template path does not fit inside image dimensions");
        }
        const int filter_w = 2 * radius + 1;
        std::vector<float> t(static_cast<std::size_t>(filter_w) * static_cast<std::size_t>(filter_w));

        double mean = 0;
        for(int dy = -radius; dy <= radius; ++dy)
        {
            for(int dx = -radius; dx <= radius; ++dx)
            {
                mean += img[static_cast<std::size_t>(c_y + dy) * width + (c_x + dx)] - mean;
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
                    x = ref;ect101(x, width);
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
            
        }
    }

}