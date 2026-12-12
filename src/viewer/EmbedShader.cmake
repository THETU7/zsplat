file(READ "${INPUT}" bytes HEX)
# SPIR-V files are little endian. Emit native uint32_t words.
string(REGEX REPLACE "(..)(..)(..)(..)" "0x\\4\\3\\2\\1u," words "${bytes}")
file(WRITE "${OUTPUT}" "inline constexpr uint32_t ${NAME}[] = {${words}};\n")
