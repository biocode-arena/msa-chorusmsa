#include "aligner.hpp"
#include <cstdlib>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <in.fasta> <out.afa> [threads]\n";
        return 1;
    }
    const std::string in_path = argv[1];
    const std::string out_path = argv[2];
    int threads = 8;
    if (argc >= 4) {
        threads = std::max(1, std::atoi(argv[3]));
    }

    try {
        auto seqs = chorus::read_fasta(in_path);
        auto aligned = chorus::run_chorus_msa(seqs, threads);
        chorus::write_afa(out_path, seqs, aligned);
    } catch (const std::exception& e) {
        std::cerr << "ChorusMSA error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
