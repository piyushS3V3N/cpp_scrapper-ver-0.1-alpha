#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>

namespace common {

inline std::array<std::uint8_t, 32> sha256_digest(std::string_view input) noexcept {
    static constexpr std::array<std::uint32_t, 64> kK = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    auto rotr = [](std::uint32_t x, unsigned int n) noexcept -> std::uint32_t {
        return (x >> n) | (x << (32u - n));
    };

    std::array<std::uint32_t, 8> h = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };

    const std::uint64_t bit_len = static_cast<std::uint64_t>(input.size()) * 8ULL;
    const std::size_t mod64 = input.size() % 64u;
    const std::size_t pad_zeros = (mod64 < 56u) ? (56u - 1u - mod64) : (64u + 56u - 1u - mod64);
    const std::size_t total_bytes = input.size() + 1u + pad_zeros + 8u;

    auto byte_at = [&](std::size_t idx) noexcept -> std::uint8_t {
        if (idx < input.size()) {
            return static_cast<std::uint8_t>(input[idx]);
        }
        if (idx == input.size()) {
            return 0x80u;
        }
        const std::size_t len_offset = total_bytes - 8u;
        if (idx >= len_offset) {
            const unsigned int shift = static_cast<unsigned int>((total_bytes - 1u - idx) * 8u);
            return static_cast<std::uint8_t>((bit_len >> shift) & 0xFFu);
        }
        return 0x00u;
    };

    std::array<std::uint32_t, 64> w{};
    for (std::size_t chunk = 0; chunk < total_bytes; chunk += 64u) {
        for (std::size_t i = 0; i < 16u; ++i) {
            const std::size_t b = chunk + i * 4u;
            w[i] = (static_cast<std::uint32_t>(byte_at(b)) << 24) |
                   (static_cast<std::uint32_t>(byte_at(b + 1u)) << 16) |
                   (static_cast<std::uint32_t>(byte_at(b + 2u)) << 8) |
                   static_cast<std::uint32_t>(byte_at(b + 3u));
        }
        for (std::size_t i = 16u; i < 64u; ++i) {
            const std::uint32_t s0 = rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3);
            const std::uint32_t s1 = rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }

        std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        std::uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];

        for (std::size_t i = 0; i < 64u; ++i) {
            const std::uint32_t s1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t temp1 = hh + s1 + ch + kK[i] + w[i];
            const std::uint32_t s0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = s0 + maj;

            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    std::array<std::uint8_t, 32> digest{};
    for (std::size_t i = 0; i < 8u; ++i) {
        digest[i * 4u]      = static_cast<std::uint8_t>((h[i] >> 24) & 0xFFu);
        digest[i * 4u + 1u] = static_cast<std::uint8_t>((h[i] >> 16) & 0xFFu);
        digest[i * 4u + 2u] = static_cast<std::uint8_t>((h[i] >> 8) & 0xFFu);
        digest[i * 4u + 3u] = static_cast<std::uint8_t>(h[i] & 0xFFu);
    }
    return digest;
}

inline std::string sha256_hex(std::string_view input) {
    const auto digest = sha256_digest(input);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (std::uint8_t byte : digest) {
        out.push_back(kHex[(byte >> 4) & 0x0Fu]);
        out.push_back(kHex[byte & 0x0Fu]);
    }
    return out;
}

} // namespace common
