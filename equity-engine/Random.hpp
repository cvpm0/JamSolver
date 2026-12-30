#pragma once


#include <cstdint>
#include <random>

// reference: https://github.com/wjakob/pcg32 (unofficial) 

struct PCG32 {
    private:
        static constexpr uint64_t MULTIPLIER = 6364136223846793005ULL;

        uint64_t state;          // RNG internal state
        uint64_t increment;  // stream selector (must be odd)

        uint32_t next() noexcept {
            uint64_t old = state;
            state = old * MULTIPLIER + increment;

            uint32_t xorshifted = ((old >> 18u) ^ old) >> 27u;
            uint32_t rot = old >> 59u;
            return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
        }
        
    
    public:
        void seed(uint64_t initstate, uint64_t initseq = 1) noexcept {
            state = 0U;
            increment = (initseq << 1u) | 1u; // odd stream selector
            next();
            state += initstate;
            next();
        }

        PCG32() noexcept {
            std::random_device rd;
            uint64_t initstate = (static_cast<uint64_t>(rd()) << 32) | rd();
            uint64_t initseq   = (static_cast<uint64_t>(rd()) << 32) | rd();
            seed(initstate, initseq);
        }

        explicit PCG32(uint64_t initstate, uint64_t initseq = 1) noexcept {
            seed(initstate, initseq);
        }

        uint32_t random_bounded(uint32_t bound) noexcept {
            if (bound <= 1) return 0;
            uint32_t threshold = (0u - bound) % bound;

            while (true) {
                uint32_t r = next();
                if (r >= threshold) {
                    return r % bound;
                }
            }
        }      

};