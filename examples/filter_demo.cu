/*
filter_demo.cu: loads real images or videos and runs a bank of ISR filters through convl2d, -saves each output as an image, -checks the output against an independent CPU calculation, -times everything

*/

#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>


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

    //Laplacian of Gaussian(LoG) filter: zero sum so that flat regions give 0 and negatice centers are bright, and positive edge regions are dark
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

    

}