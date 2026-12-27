#include "kernels.hpp"

#include <iostream>

int main() {
    const auto hw = tiger::hardware();
    std::cout << std::boolalpha
              << "{\"tiger_lake\":" << hw.tiger_lake << ",\"avx2\":" << hw.avx2
              << ",\"avx512\":" << hw.avx512 << ",\"vnni\":" << hw.vnni
              << ",\"tigerlake_isa\":" << hw.tigerlake_isa << ",\"xcr0\":" << hw.xcr0 << "}\n";
#ifdef TIGER_PORTABLE
    return 0;
#else
    return hw.tiger_lake && hw.tigerlake_isa ? 0 : 1;
#endif
}
