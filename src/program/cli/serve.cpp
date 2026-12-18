#include "serve.hpp"

#include "aether/log.hpp"
#include "aether/platform/file.hpp"
#include "aether/platform/process.hpp"
#include "aether/platform/system.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace aether::program::cli {

/// `aether serve [MODEL.aether | MODELS_DIR | --config FILE | --models-dir DIR] [--python PY] [server args...]`:
/// runs the Python server over this binary.  The server gets `--engine-bin` and the arguments with their model, config,
/// and models-dir paths made absolute; a MODEL.aether argument stands for `--model MODEL.aether`, and a directory
/// argument stands for `--models-dir DIR`.  With no model or config, the server starts in library mode so a `.aether`
/// pack can be picked and loaded from the web console.
/// Only returns on failure.
int serve_subcommand(int argc, char** argv) {
    std::string python;
    std::vector<std::string> extra;
    bool have_model = false;
    // the working directory changes below: the paths the server reads must not depend on it
    auto absolute = [](const std::string& path) {
        if (path.empty()) {
            aether::log::error("aether serve", "path argument cannot be empty");
            std::exit(2);
        }
        // Leave `~` paths untouched so Python's os.path.expanduser resolves the user's home directory
        if (path[0] == '~') return path;
        std::string real;
        if (!aether::platform::absolute_path(path, real)) {
            aether::log::error("aether serve", "cannot open %s", path.c_str());
            std::exit(1);
        }
        return real;
    };
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) { aether::log::error("aether serve", "%s needs a value", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        // the `--config=FILE`, `--model=FILE`, and `--models-dir=DIR` spellings take the same path handling
        auto joined = [&](const char* flag) -> const char* {
            const size_t n = std::strlen(flag);
            if (a.size() >= n + 1 && a.compare(0, n, flag) == 0 && a[n] == '=') {
                if (a.size() == n + 1) {
                    aether::log::error("aether serve", "%s needs a value", flag);
                    std::exit(2);
                }
                return a.c_str() + n + 1;
            }
            return nullptr;
        };
        if (const char* v = joined("--model")) { extra.insert(extra.end(), {"--model", absolute(v)}); have_model = true; }
        else if (const char* v = joined("--config")) extra.insert(extra.end(), {"--config", absolute(v)});
        else if (const char* v = joined("--models-dir")) extra.insert(extra.end(), {"--models-dir", absolute(v)});
        else if (a == "--python") python = value();
        else if (a == "--model") { extra.insert(extra.end(), {a, absolute(value())}); have_model = true; }
        else if (a == "--config") extra.insert(extra.end(), {a, absolute(value())});
        else if (a == "--models-dir") extra.insert(extra.end(), {a, absolute(value())});
        // only the first argument can be MODEL.aether or a MODELS_DIR; a later bare word is the value of the option before it
        else if (i == 2 && !have_model && !a.empty() && a[0] != '-') {
            std::error_code ec;
            const std::string abs = absolute(a);
            bool is_dir = false;
            if (!abs.empty() && abs[0] != '~') {
#if defined(_WIN32)
                is_dir = std::filesystem::is_directory(std::filesystem::path(aether::platform::to_wide_path(abs)), ec);
#else
                is_dir = std::filesystem::is_directory(std::filesystem::path(abs), ec);
#endif
            }
            if (is_dir) {
                extra.insert(extra.end(), {"--models-dir", abs});
            } else {
                extra.insert(extra.end(), {"--model", abs});
                have_model = true;
            }
        }
        else extra.push_back(a);
    }
    const std::string exe = aether::platform::module_path();
    if (exe.empty()) { aether::log::error("aether serve", "cannot find this binary"); return 1; }
    const std::string src_dir = aether::platform::install_root();
    if (src_dir.empty()) { aether::log::error("aether serve", "cannot find the directory above this binary"); return 1; }
    if (python.empty()) python = aether::platform::python_interpreter(src_dir);
    if (aether::platform::set_working_dir(src_dir) != 0) {
        aether::log::error("aether serve", "cannot enter %s", src_dir.c_str());
        return 1;
    }
    std::vector<std::string> args = {python, "-m", "serve.server", "--engine-bin", exe};
    args.insert(args.end(), extra.begin(), extra.end());
    // Does not return when it works. Windows has no exec, so this process waits for the server and ends with the
    // server's exit code. Reaching the line below means the server never started, and errno says why.
    aether::platform::exec_replacing(args);
    aether::log::error("aether serve", "cannot run %s: %s", python.c_str(), std::strerror(errno));
    return 1;
}

}  // namespace aether::program::cli
