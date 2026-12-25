// draw-server's HTTP loop (plan D6/D10): the speech.cpp server shape - one Pipeline,
// one generation at a time, OpenAI-style error objects.
#pragma once

#include <string>

namespace draw {

/** Blocks serving HTTP until SIGTERM/SIGINT. Returns the process exit code. */
int serve(const std::string &models_dir, const std::string &tokenizer_dir,
          const std::string &host, int port);

}  // namespace draw
