#include <toml++/toml.hpp>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
#include <sstream>
#include <string_view>

#include "analysis.h"
#include "codegen.h"

namespace fs = std::filesystem;

static uint32_t ParseAddr(std::string_view s) { return uint32_t(std::stoul(std::string(s), nullptr, 0)); }

static std::optional<int64_t> Num(const toml::table* t, const char* key) {
    return t ? (*t)[key].value<int64_t>() : std::nullopt;
}

// "ret" or an address, as a number or a string
static bool ParseExit(const toml::node* n, Hook::Exit& e) {
    if (!n) return true;
    e.set = true;
    if (auto i = n->value<int64_t>()) {
        e.to = uint32_t(*i);
        return true;
    }
    auto s = n->value<std::string>();
    if (!s) return false;
    if (*s == "ret") {
        e.ret = true;
        return true;
    }
    try {
        e.to = ParseAddr(*s);
    } catch (...) {
        return false;
    }
    return true;
}

// Keys beyond [xbe], [functions], [symbols], [data] and [layout]:
//   [xbe] data_ranges = [[lo, hi], ...]  bytes in code sections that are never code, hi exclusive
//   [xbe] trace = [address, ...]  log each call of these functions (caller, arguments) and its eax
//   [[hook]] at, call, after, on_true, on_false  call a host function before or after a guest instruction;
//     on_true/on_false make it return bool and name "ret" or an instruction of the same function to jump to
//   [[function]] at, end  an entry decoded no further than end (exclusive); it also stops other walks
//   [[switch]] at, targets  the targets of an indirect jmp, replacing table detection
//   [xbe] xdk = build  includes <--xdk folder>/<build>/layout.toml
//   [xbe] named = true  functions in [symbols] and [names] are called sub_<name>, not sub_<address>, and the DLL
//     exports X86Symbols, every name's address in this image
//   [names] name = address  the game's own functions the host replaces or calls, with [xbe] named
//   [abi] name = ["esi", "stack", ...]  where a [symbols] function takes each API argument when the image does not
//     use the convention the host declares: a register, or "stack" for the next stack slot, which the callee pops
static bool LoadConfig(const fs::path& path, Config& cfg, const fs::path& xdk_dir) {
    toml::table t;
    try {
        t = toml::parse_file(path.string());
    } catch (const toml::parse_error& e) {
        std::fprintf(stderr, "%s: %s\n", path.string().c_str(), std::string(e.description()).c_str());
        return false;
    }
    fs::path dir = path.parent_path();
    if (auto v = t["xbe"]["xdk"].value<int64_t>()) {
        if (xdk_dir.empty()) {
            std::fprintf(stderr, "%s: [xbe] xdk = %lld needs --xdk <the SDK's xdk folder>\n", path.string().c_str(), (long long)*v);
            return false;
        }
        fs::path layout = xdk_dir / std::to_string(*v) / "layout.toml";
        if (!fs::exists(layout)) {
            std::fprintf(stderr, "%s: [xbe] xdk = %lld: %s does not exist\n", path.string().c_str(), (long long)*v,
                         layout.string().c_str());
            return false;
        }
        if (!LoadConfig(layout, cfg, xdk_dir)) return false;
    }
    auto includes = t["includes"].as_array();
    if (includes)
        for (auto& i : *includes)
            if (auto s = i.value<std::string>())
                if (!LoadConfig(dir / *s, cfg, xdk_dir)) return false;
    if (auto v = t["xbe"]["path"].value<std::string>()) cfg.xbe_path = *v;
    if (auto v = t["xbe"]["title"].value<int64_t>()) cfg.title = uint32_t(*v);
    if (auto v = t["xbe"]["entry"].value<int64_t>()) cfg.entry = uint32_t(*v);
    if (auto a = t["xbe"]["trace"].as_array())
        for (auto& i : *a) cfg.trace.insert(uint32_t(i.value_or(int64_t(0))));
    if (auto v = t["xbe"]["out"].value<std::string>()) cfg.out_dir = *v;
    if (auto v = t["xbe"]["library"].value<std::string>()) cfg.library = *v;
    if (auto v = t["xbe"]["partitions"].value<int64_t>()) cfg.partitions = uint32_t(*v);
    if (auto v = t["xbe"]["gap_fill"].value<bool>()) cfg.gap_fill = *v;
    if (auto v = t["xbe"]["pointer_seeds"].value<bool>()) cfg.pointer_seeds = *v;
    if (auto v = t["xbe"]["named"].value<bool>()) cfg.named = *v;
    if (auto a = t["xbe"]["code_sections"].as_array())
        for (auto& i : *a)
            if (auto s = i.value<std::string>()) cfg.code_sections.push_back(*s);
    if (auto a = t["xbe"]["code_prefixes"].as_array())
        for (auto& i : *a)
            if (auto s = i.value<std::string>()) cfg.code_prefixes.push_back(*s);
    if (auto a = t["xbe"]["data_ranges"].as_array())
        for (auto& i : *a)
            if (auto r = i.as_array(); r && r->size() == 2)
                cfg.data_ranges.push_back({uint32_t(r->get(0)->value<int64_t>().value_or(0)),
                                           uint32_t(r->get(1)->value<int64_t>().value_or(0))});
    if (auto f = t["functions"].as_table())
        for (auto& [k, v] : *f) cfg.functions[ParseAddr(k.str())] = v.value<std::string>().value_or("");
    for (auto [key, out] : {std::pair{"symbols", &cfg.symbols}, std::pair{"data", &cfg.data}, std::pair{"names", &cfg.names}})
        if (auto f = t[key].as_table())
            for (auto& [k, v] : *f) (*out)[std::string(k.str())] = uint32_t(v.value<int64_t>().value_or(0));
    if (auto f = t["layout"].as_table())
        for (auto& [k, v] : *f)
            if (auto i = v.value<int64_t>()) cfg.layout[std::string(k.str())] = uint32_t(*i);
    if (auto f = t["abi"].as_table())
        for (auto& [k, v] : *f) {
            std::string name(k.str());
            auto fail = [&](const std::string& why) {
                std::fprintf(stderr, "%s: [abi] %s: %s\n", path.string().c_str(), name.c_str(), why.c_str());
                return false;
            };
            auto a = v.as_array();
            if (!a) return fail("not an array of argument locations");
            if (a->size() > 16) return fail("more than 16 arguments");
            std::vector<std::string> locs;
            for (auto& x : *a) {
                std::string s = x.value<std::string>().value_or("");
                static const std::set<std::string> known{"stack", "eax", "ebx", "ecx", "edx", "esi", "edi", "ebp"};
                if (!known.count(s)) return fail("\"" + s + "\" is not stack, eax, ebx, ecx, edx, esi, edi or ebp");
                if (s != "stack" && std::count(locs.begin(), locs.end(), s)) return fail(s + " holds two arguments");
                locs.push_back(s);
            }
            cfg.abi[name] = locs;
        }
    auto bad = [&](const char* key) {
        std::fprintf(stderr, "%s: bad [[%s]] entry\n", path.string().c_str(), key);
        return false;
    };
    if (auto a = t["hook"].as_array())
        for (auto& e : *a) {
            auto h = e.as_table();
            auto at = Num(h, "at");
            auto call = h ? (*h)["call"].value<std::string>() : std::nullopt;
            Hook k;
            if (!at || !call || !ParseExit(h->get("on_true"), k.on_true) || !ParseExit(h->get("on_false"), k.on_false))
                return bad("hook");
            k.at = uint32_t(*at);
            k.call = *call;
            k.after = (*h)["after"].value_or(false);
            cfg.hooks.emplace(k.at, k);
        }
    if (auto a = t["function"].as_array())
        for (auto& e : *a) {
            auto at = Num(e.as_table(), "at");
            if (!at) return bad("function");
            cfg.functions.emplace(uint32_t(*at), "");
            cfg.function_ends[uint32_t(*at)] = uint32_t(Num(e.as_table(), "end").value_or(0));
        }
    if (auto a = t["switch"].as_array())
        for (auto& e : *a) {
            auto h = e.as_table();
            auto at = Num(h, "at");
            auto ts = h ? (*h)["targets"].as_array() : nullptr;
            if (!at || !ts || ts->empty()) return bad("switch");
            auto& v = cfg.switches[uint32_t(*at)];
            v.clear();
            for (auto& x : *ts) {
                auto i = x.value<int64_t>();
                if (!i) return bad("switch");
                v.push_back(uint32_t(*i));
            }
        }
    for (auto& [name, va] : cfg.symbols)
        if (va) cfg.functions.emplace(va, name);
    for (auto& [name, va] : cfg.names)
        if (va) cfg.functions.emplace(va, name);
    return true;
}

// overrides that analysis could not apply are config mistakes
static bool CheckOverrides(const Analysis& an) {
    bool ok = true;
    for (auto& [at, end] : an.cfg.function_ends)
        if (!an.functions.count(at) || (end && end <= at)) {
            std::fprintf(stderr, "[[function]] %08X: not decodable code or end not above it\n", at);
            ok = false;
        }
    for (auto& [at, targets] : an.cfg.switches) {
        const Insn* i = an.InsnAt(at);
        if (!i || i->flow != Flow::JmpIndirect) {
            std::fprintf(stderr, "[[switch]] %08X: not a decoded indirect jmp\n", at);
            ok = false;
        }
        for (uint32_t t : targets)
            if (!an.InsnAt(t)) {
                std::fprintf(stderr, "[[switch]] %08X: target %08X is not a decoded instruction\n", at, t);
                ok = false;
            }
    }
    return ok;
}

static void WriteIfChangedFile(const fs::path& p, const std::string& text) {
    std::ifstream in(p, std::ios::binary);
    if (in) {
        std::string old((std::istreambuf_iterator<char>(in)), {});
        if (old == text) return;
    }
    std::ofstream out(p, std::ios::binary);
    out << text;
}

static bool EmitHeadersOnly(const Config& cfg, const fs::path& root, const fs::path& out_dir) {
    fs::create_directories(out_dir);
    auto fmt = [](const char* f, auto... vals) {
        char buf[1024];
        std::snprintf(buf, sizeof(buf), f, vals...);
        return std::string(buf);
    };

    std::string syms = "#pragma once\n";
    syms += fmt("#define IMAGE_XBE \"%s\"\n", fs::path(cfg.xbe_path).filename().string().c_str());
    std::map<std::string, uint32_t> functions = cfg.symbols;
    functions.insert(cfg.names.begin(), cfg.names.end());
    std::map<uint32_t, std::string> named;
    std::set<std::string> export_funcs;
    uint32_t absent_idx = 0;
    std::string ids;
    for (auto& [name, va] : functions) {
        uint32_t a = va ? va : 0xFFFF0000u + absent_idx++;
        syms += fmt("#define SYM_%s %08X\n#define HAS_%s %d\n", name.c_str(), a, name.c_str(), va ? 1 : 0);
        if (cfg.named) {
            auto [at, fresh] = named.emplace(a, name);
            if (!fresh) {
                std::fprintf(stderr, "[xbe] named: %s and %s are one function, %08X\n", at->second.c_str(), name.c_str(), a);
                return false;
            }
            ids += " \\\n\tX(" + name + ")";
            export_funcs.insert("sub_" + name);
        } else {
            export_funcs.insert(fmt("sub_%08X", a));
        }
    }
    for (auto& [va, _] : cfg.functions) {
        if (!cfg.named) export_funcs.insert(fmt("sub_%08X", va));
    }
    for (auto& [name, va] : cfg.data) {
        syms += fmt("#define SYM_%s %08X\n#define HAS_%s %d\n", name.c_str(), va, name.c_str(), va ? 1 : 0);
        ids += " \\\n\tX(" + name + ")";
    }
    if (cfg.named) syms += "#define IMAGE_NAMED 1\n#define IMAGE_SYMBOLS(X)" + ids + "\n";
    for (auto& [name, v] : cfg.layout) syms += fmt("#define XDK_%s 0x%X\n", name.c_str(), v);
    if (!cfg.abi.empty()) {
        syms += "#define IMAGE_ABI(X)";
        for (auto& [name, locs] : cfg.abi) {
            syms += " \\\n\tX(" + name;
            for (auto& l : locs) syms += ", " + l;
            syms += ")";
        }
        syms += "\n";
    }
    WriteIfChangedFile(out_dir / "image_symbols.h", syms);

    std::map<std::string, bool> hooks;
    for (auto& [va, h] : cfg.hooks) hooks.emplace(h.call, h.Returns());
    std::string hook_exports = "#pragma once\n";
    if (!hooks.empty()) {
        hook_exports += "#ifdef _WIN32\n";
        for (auto& [name, returns] : hooks) {
            const char* result = returns ? "_N" : "X";
            hook_exports += fmt("#pragma comment(linker, \"/EXPORT:?%s@@YA%sAEAUX86Context@@PEAE@Z\")\n", name.c_str(), result);
        }
        hook_exports += "#endif\n";
    }
    WriteIfChangedFile(out_dir / "hook_exports.h", hook_exports);

    // Scan src/ for explicit X86_EXTERN_FUNC(__imp__sub_... / sub_...) references so Windows code.lib links without an XBE
    std::error_code ec;
    fs::path src_dir = root / "src";
    if (fs::is_directory(src_dir, ec)) {
        for (auto& entry : fs::recursive_directory_iterator(src_dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            std::string ext = entry.path().extension().string();
            if (ext != ".cpp" && ext != ".h" && ext != ".hpp") continue;
            std::ifstream f(entry.path(), std::ios::binary);
            if (!f) continue;
            std::string text((std::istreambuf_iterator<char>(f)), {});
            const std::string needle = "X86_EXTERN_FUNC(";
            for (size_t pos = 0; (pos = text.find(needle, pos)) != std::string::npos; pos += needle.size()) {
                size_t start = pos + needle.size();
                while (start < text.size() && std::isspace(static_cast<unsigned char>(text[start]))) ++start;
                size_t end = text.find(')', start);
                if (end == std::string::npos) break;
                std::string tok = text.substr(start, end - start);
                while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) tok.pop_back();
                if (tok.rfind("__imp__", 0) == 0) tok = tok.substr(7);
                bool ok_ident = tok.rfind("sub_", 0) == 0 && tok.size() > 4;
                for (char c : tok) ok_ident &= (std::isalnum(static_cast<unsigned char>(c)) || c == '_');
                if (ok_ident) export_funcs.insert(tok);
            }
        }
    }

    std::string library = fmt("LIBRARY %s\nEXPORTS\n", cfg.library.c_str());
    std::string exports;
    std::string aliases;
    for (const char* table : {"X86FuncMappings", "X86Continuations", "X86CodeBase", "X86CodeEnd", "X86EntryPoint"})
        exports += fmt("    %s DATA\n", table);
    if (cfg.named) exports += "    X86Symbols DATA\n";
    for (const std::string& name : export_funcs) {
        exports += fmt("    __imp__%s\n", name.c_str());
        aliases += fmt("    %s == __imp__%s\n", name.c_str(), name.c_str());
    }
    WriteIfChangedFile(out_dir / "imports.def", library + exports + aliases);
    std::fprintf(stderr, "headers-only: wrote image_symbols.h, hook_exports.h, imports.def (%zu functions)\n",
                 export_funcs.size());
    return true;
}

int main(int argc, char** argv) {
    std::vector<std::string> args;
    fs::path xdk_dir;
    bool headers_only = false;
    bool usage = false;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--headers-only") == 0) headers_only = true;
        else if (std::strcmp(argv[i], "--xdk") != 0) args.push_back(argv[i]);
        else if (++i < argc) xdk_dir = argv[i];
        else usage = true;
    }
    if (args.empty() || usage) {
        std::fprintf(stderr, "usage: xbe_recomp [--headers-only] <config.toml> [xbe/out override] [out override] [--xdk <SDK xdk folder>]\n");
        return 1;
    }
    Config cfg;
    fs::path cfg_path = args[0];
    if (!LoadConfig(cfg_path, cfg, xdk_dir)) return 1;
    if (cfg.library.empty()) {
        std::fprintf(stderr, "%s: [xbe] needs library = \"<exe>.dll\", the game code DLL the executable loads\n", args[0].c_str());
        return 1;
    }
    if (!cfg.names.empty() && !cfg.named) {
        std::fprintf(stderr, "%s: [names] needs [xbe] named = true\n", args[0].c_str());
        return 1;
    }
    for (auto& [name, va] : cfg.names)
        if (cfg.symbols.count(name)) {
            std::fprintf(stderr, "%s: %s is in both [symbols] and [names]\n", args[0].c_str(), name.c_str());
            return 1;
        }
    for (auto& [name, locs] : cfg.abi)
        if (!cfg.symbols.count(name)) {
            std::fprintf(stderr, "%s: [abi] %s is not a [symbols] name\n", args[0].c_str(), name.c_str());
            return 1;
        }
    fs::path root = cfg_path.parent_path().parent_path();  // the config sits in <game>/config
    if (headers_only) {
        fs::path out_dir = args.size() > 1 ? fs::path(args[1]) : root / cfg.out_dir;
        return EmitHeadersOnly(cfg, root, out_dir) ? 0 : 1;
    }
    fs::path xbe_path = args.size() > 1 ? fs::path(args[1]) : root / cfg.xbe_path;
    fs::path out_dir = args.size() > 2 ? fs::path(args[2]) : root / cfg.out_dir;

    std::ifstream f(xbe_path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", xbe_path.string().c_str());
        return 1;
    }
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)), {});
    xbe::Image img;
    std::string err;
    if (!img.Parse(std::move(data), err)) {
        std::fprintf(stderr, "%s: %s\n", xbe_path.string().c_str(), err.c_str());
        return 1;
    }
    std::fprintf(stderr, "%s: title %08X entry %08X kernel thunk %08X\n", xbe_path.filename().string().c_str(),
                 img.title_id, img.entry, img.kernel_thunk);
    if ((cfg.title && cfg.title != img.title_id) || (cfg.entry && cfg.entry != img.entry)) {
        std::fprintf(stderr, "%s was written for title %08X entry %08X, not this image: delete it so build.bat writes a new one\n",
                     args[0].c_str(), cfg.title, cfg.entry);
        return 1;
    }

    Analysis an(img, cfg);
    an.Run();
    if (!CheckOverrides(an)) return 1;
    fs::create_directories(out_dir);
    CodeGen gen(an, out_dir);
    return gen.Run() ? 0 : 1;
}
