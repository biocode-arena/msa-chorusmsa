#pragma once
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace chorus {

static constexpr int NUM_AA = 20;
static constexpr int AA_EXT = 21;

static inline int char_to_aa(char c) {
    char uc = (c >= 'a' && c <= 'z') ? static_cast<char>(c - 32) : c;
    switch (uc) {
        case 'A': return 0;
        case 'R': return 1;
        case 'N': return 2;
        case 'D': return 3;
        case 'C': return 4;
        case 'Q': return 5;
        case 'E': return 6;
        case 'G': return 7;
        case 'H': return 8;
        case 'I': return 9;
        case 'L': return 10;
        case 'K': return 11;
        case 'M': return 12;
        case 'F': return 13;
        case 'P': return 14;
        case 'S': return 15;
        case 'T': return 16;
        case 'W': return 17;
        case 'Y': return 18;
        case 'V': return 19;
        default:  return 20;
    }
}

static inline bool is_gap_char(char c) {
    return c == '-' || c == '~' || c == '.' || c == '+' || c == '#';
}

struct Sequence {
    std::string header;
    std::string id;
    std::string raw;
    std::vector<uint8_t> aa;
};

inline std::vector<Sequence> read_fasta(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Cannot open input file: " + path);
    }
    std::vector<Sequence> seqs;
    std::string line;
    bool have_seq = false;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' ||
                                 line.back() == ' ' || line.back() == '\t')) {
            line.pop_back();
        }
        size_t start = 0;
        while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) {
            ++start;
        }
        if (start >= line.size()) continue;
        if (line[start] == '>') {
            Sequence s;
            s.header = line.substr(start + 1);
            size_t i = 0;
            while (i < s.header.size() &&
                   (s.header[i] == ' ' || s.header[i] == '\t' || s.header[i] == ',')) {
                ++i;
            }
            size_t j = i;
            while (j < s.header.size() &&
                   s.header[j] != ' ' && s.header[j] != '\t' && s.header[j] != ',') {
                ++j;
            }
            s.id = s.header.substr(i, j - i);
            seqs.push_back(std::move(s));
            have_seq = true;
        } else {
            if (!have_seq) {
                throw std::runtime_error("Sequence data before first '>' header");
            }
            Sequence& cur = seqs.back();
            for (size_t k = start; k < line.size(); ++k) {
                char c = line[k];
                if (c == ' ' || c == '\t' || is_gap_char(c)) continue;
                char uc = (c >= 'a' && c <= 'z') ? static_cast<char>(c - 32) : c;
                cur.raw.push_back(uc);
                cur.aa.push_back(static_cast<uint8_t>(char_to_aa(uc)));
            }
        }
    }
    if (seqs.empty()) {
        throw std::runtime_error("No sequences found in input FASTA");
    }
    return seqs;
}

inline void write_afa(const std::string& path,
                      const std::vector<Sequence>& seqs,
                      const std::vector<std::string>& aligned) {
    if (seqs.size() != aligned.size()) {
        throw std::runtime_error("Internal error: sequence count mismatch");
    }
    size_t width = aligned.empty() ? 0 : aligned[0].size();
    for (size_t i = 0; i < seqs.size(); ++i) {
        if (aligned[i].size() != width) {
            throw std::runtime_error("Internal error: ragged alignment row");
        }
        std::string ungap;
        ungap.reserve(seqs[i].raw.size());
        for (char c : aligned[i]) {
            if (c != '-') ungap.push_back(c);
        }
        if (ungap != seqs[i].raw) {
            throw std::runtime_error("Internal error: ungapped residues changed for " + seqs[i].id);
        }
    }
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Cannot open output file: " + path);
    }
    for (size_t i = 0; i < seqs.size(); ++i) {
        out << '>' << seqs[i].header << '\n';
        const std::string& row = aligned[i];
        if (row.empty()) {
            out << '\n';
            continue;
        }
        for (size_t pos = 0; pos < row.size(); pos += 80) {
            size_t len = std::min<size_t>(80, row.size() - pos);
            out.write(row.data() + pos, static_cast<std::streamsize>(len));
            out << '\n';
        }
    }
}

} // namespace chorus
