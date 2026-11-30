#pragma once

#include <cstdio>

// gravity release version (CHANGELOG.md, tag gravity-v<version>); "build" stays upstream llama.cpp build info
#define GRAVITY_VERSION "0.1.1"

int llama_build_number(void);

const char * llama_commit(void);
const char * llama_compiler(void);

const char * llama_build_target(void);
const char * llama_build_info(void);

void llama_print_build_info(const char *, FILE * = stderr);
