#include <karyo/workspace.hpp>

#include <sqlite3.h>
#include <zstd.h>

#include <atomic>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace karyo {

namespace {

// Self-contained SHA-256 for content-addressed blob store & commit IDs
class Sha256 {
 public:
  Sha256() { reset(); }

  void update(const uint8_t* data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
      buf_[buf_len_++] = data[i];
      if (buf_len_ == 64) {
        transform(buf_);
        bit_len_ += 512;
        buf_len_ = 0;
      }
    }
  }

  std::string hex_digest() {
    uint64_t total_bits = bit_len_ + buf_len_ * 8;
    buf_[buf_len_++] = 0x80;
    if (buf_len_ > 56) {
      while (buf_len_ < 64)
        buf_[buf_len_++] = 0;
      transform(buf_);
      buf_len_ = 0;
    }
    while (buf_len_ < 56)
      buf_[buf_len_++] = 0;
    for (int i = 7; i >= 0; --i) {
      buf_[buf_len_++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xFF);
    }
    transform(buf_);

    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (uint32_t h : state_) {
      oss << std::setw(8) << h;
    }
    return oss.str();
  }

  static std::string hash(const uint8_t* data, size_t len) {
    Sha256 s;
    s.update(data, len);
    return s.hex_digest();
  }

  static std::string hash(const std::string& str) {
    return hash(reinterpret_cast<const uint8_t*>(str.data()), str.size());
  }

 private:
  static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

  void reset() {
    state_ = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    bit_len_ = 0;
    buf_len_ = 0;
  }

  void transform(const uint8_t block[64]) {
    static constexpr uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) | (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(block[i * 4 + 2]) << 8) | static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];

    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t temp1 = h + S1 + ch + k[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t temp2 = S0 + maj;

      h = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }

    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
  }

  std::array<uint32_t, 8> state_{};
  uint64_t bit_len_ = 0;
  uint8_t buf_[64]{};
  size_t buf_len_ = 0;
};

int64_t now_epoch_ms() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch())
      .count();
}

void exec_sql(sqlite3* db, const char* sql) {
  char* err = nullptr;
  int rc = sqlite3_exec(db, sql, nullptr, nullptr, &err);
  if (rc != SQLITE_OK) {
    std::string msg = err ? err : sqlite3_errmsg(db);
    if (err) sqlite3_free(err);
    throw std::runtime_error("SQLite error: " + msg);
  }
}

void prepare_sql(sqlite3* db, const char* sql, sqlite3_stmt** out) {
  if (sqlite3_prepare_v2(db, sql, -1, out, nullptr) != SQLITE_OK) {
    throw std::runtime_error(std::string("SQLite prepare error: ") + sqlite3_errmsg(db));
  }
}

void step_done(sqlite3* db, sqlite3_stmt* stmt) {
  if (sqlite3_step(stmt) != SQLITE_DONE) {
    throw std::runtime_error(std::string("SQLite step error: ") + sqlite3_errmsg(db));
  }
}

void rollback_quietly(sqlite3* db) noexcept {
  if (db && !sqlite3_get_autocommit(db)) {
    sqlite3_exec(db, "ROLLBACK;", nullptr, nullptr, nullptr);
  }
}

uint64_t current_pid() noexcept {
#ifdef _WIN32
  return static_cast<uint64_t>(_getpid());
#else
  return static_cast<uint64_t>(getpid());
#endif
}

std::string col_text(sqlite3_stmt* stmt, int col) {
  const unsigned char* txt = sqlite3_column_text(stmt, col);
  return txt ? std::string(reinterpret_cast<const char*>(txt)) : std::string();
}

struct StmtGuard {
  sqlite3_stmt* stmt = nullptr;
  ~StmtGuard() {
    if (stmt) sqlite3_finalize(stmt);
  }
};

}  // namespace

struct Workspace::Impl {
  sqlite3* db = nullptr;
  std::filesystem::path objects_dir;

  ~Impl() {
    if (db) sqlite3_close(db);
  }

  void set_meta(const std::string& key, const std::string& val) {
    StmtGuard g;
    prepare_sql(db, "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", &g.stmt);
    sqlite3_bind_text(g.stmt, 1, key.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(g.stmt, 2, val.c_str(), -1, SQLITE_TRANSIENT);
    step_done(db, g.stmt);
  }

  std::string get_meta(const std::string& key, const std::string& def = "") const {
    StmtGuard g;
    prepare_sql(db, "SELECT value FROM meta WHERE key = ?", &g.stmt);
    sqlite3_bind_text(g.stmt, 1, key.c_str(), -1, SQLITE_TRANSIENT);
    if (sqlite3_step(g.stmt) == SQLITE_ROW) {
      const auto* txt = reinterpret_cast<const char*>(sqlite3_column_text(g.stmt, 0));
      return txt ? std::string(txt) : def;
    }
    return def;
  }

  std::string resolve_ref(const std::string& ref) const {
    if (ref.empty() || ref == "HEAD") {
      return get_meta("head_commit");
    }
    // Check branch table first
    {
      StmtGuard g;
      prepare_sql(db, "SELECT commit_id FROM branches WHERE name = ?", &g.stmt);
      sqlite3_bind_text(g.stmt, 1, ref.c_str(), -1, SQLITE_TRANSIENT);
      if (sqlite3_step(g.stmt) == SQLITE_ROW) {
        return col_text(g.stmt, 0);
      }
    }
    // Check commit table (exact or prefix match)
    {
      StmtGuard g;
      prepare_sql(db, "SELECT id FROM commits WHERE id LIKE ? LIMIT 1", &g.stmt);
      std::string pat = ref + "%";
      sqlite3_bind_text(g.stmt, 1, pat.c_str(), -1, SQLITE_TRANSIENT);
      if (sqlite3_step(g.stmt) == SQLITE_ROW) {
        return col_text(g.stmt, 0);
      }
    }
    throw std::runtime_error("Unknown workspace ref: " + ref);
  }
};

static const char* kSchemaSQL = R"SQL(
CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS functions (
  va INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  size_hint INTEGER NOT NULL,
  source TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS commits (
  id TEXT PRIMARY KEY,
  parent_id TEXT NOT NULL,
  branch TEXT NOT NULL,
  message TEXT NOT NULL,
  timestamp INTEGER NOT NULL,
  metrics_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS branches (
  name TEXT PRIMARY KEY,
  commit_id TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS function_states (
  commit_id TEXT NOT NULL,
  va INTEGER NOT NULL,
  ir_blob_hash TEXT NOT NULL,
  overlay_blob_hash TEXT NOT NULL,
  blocks INTEGER NOT NULL,
  insns INTEGER NOT NULL,
  allocas INTEGER NOT NULL,
  loads INTEGER NOT NULL,
  stores INTEGER NOT NULL,
  intrinsics INTEGER NOT NULL,
  indirect_brs INTEGER NOT NULL,
  PRIMARY KEY (commit_id, va)
);

CREATE TABLE IF NOT EXISTS working_states (
  va INTEGER PRIMARY KEY,
  ir_blob_hash TEXT NOT NULL,
  overlay_blob_hash TEXT NOT NULL,
  blocks INTEGER NOT NULL,
  insns INTEGER NOT NULL,
  allocas INTEGER NOT NULL,
  loads INTEGER NOT NULL,
  stores INTEGER NOT NULL,
  intrinsics INTEGER NOT NULL,
  indirect_brs INTEGER NOT NULL
);
)SQL";

std::unique_ptr<Workspace> Workspace::create(const std::string& workspace_dir, const std::string& binary_path,
                                             Arch arch, VA image_base, VA entry_point, const std::string& sha256) {
  std::filesystem::path dir(workspace_dir);
  std::filesystem::create_directories(dir / "objects");

  auto ws = std::unique_ptr<Workspace>(new Workspace());
  ws->dir_ = dir.string();
  ws->impl_ = std::make_unique<Impl>();
  ws->impl_->objects_dir = dir / "objects";

  std::filesystem::path db_path = dir / "state.sqlite";
  if (sqlite3_open(db_path.c_str(), &ws->impl_->db) != SQLITE_OK) {
    throw std::runtime_error("Failed to open SQLite DB: " + db_path.string());
  }
  sqlite3_busy_timeout(ws->impl_->db, 5000);
  exec_sql(ws->impl_->db, "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;");
  exec_sql(ws->impl_->db, kSchemaSQL);

  ws->impl_->set_meta("binary_path", binary_path);
  ws->impl_->set_meta("arch", arch_name(arch));
  ws->impl_->set_meta("image_base", std::to_string(image_base));
  ws->impl_->set_meta("entry_point", std::to_string(entry_point));
  ws->impl_->set_meta("sha256", sha256);

  // Create root commit on 'main' if not already initialized
  if (ws->impl_->get_meta("head_commit").empty()) {
    int64_t ts = now_epoch_ms();
    std::string root_id = Sha256::hash("root:" + sha256 + ":" + std::to_string(ts)).substr(0, 16);
    exec_sql(ws->impl_->db, "BEGIN IMMEDIATE;");
    try {
      StmtGuard g;
      prepare_sql(ws->impl_->db,
                  "INSERT INTO commits(id, parent_id, branch, message, timestamp, metrics_json) "
                  "VALUES(?, '', 'main', 'Initial workspace import', ?, '{}')",
                  &g.stmt);
      sqlite3_bind_text(g.stmt, 1, root_id.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_int64(g.stmt, 2, ts);
      step_done(ws->impl_->db, g.stmt);

      StmtGuard b;
      prepare_sql(ws->impl_->db, "INSERT OR REPLACE INTO branches(name, commit_id) VALUES('main', ?)", &b.stmt);
      sqlite3_bind_text(b.stmt, 1, root_id.c_str(), -1, SQLITE_TRANSIENT);
      step_done(ws->impl_->db, b.stmt);

      ws->impl_->set_meta("current_branch", "main");
      ws->impl_->set_meta("head_commit", root_id);
      exec_sql(ws->impl_->db, "COMMIT;");
    } catch (...) {
      rollback_quietly(ws->impl_->db);
      throw;
    }
  }
  return ws;
}

std::unique_ptr<Workspace> Workspace::open(const std::string& workspace_dir) {
  std::filesystem::path dir(workspace_dir);
  std::filesystem::path db_path = dir / "state.sqlite";
  if (!std::filesystem::exists(db_path)) {
    throw std::runtime_error("Workspace not found: " + db_path.string());
  }

  auto ws = std::unique_ptr<Workspace>(new Workspace());
  ws->dir_ = dir.string();
  ws->impl_ = std::make_unique<Impl>();
  ws->impl_->objects_dir = dir / "objects";
  std::filesystem::create_directories(ws->impl_->objects_dir);

  if (sqlite3_open(db_path.c_str(), &ws->impl_->db) != SQLITE_OK) {
    throw std::runtime_error("Failed to open SQLite DB: " + db_path.string());
  }
  sqlite3_busy_timeout(ws->impl_->db, 5000);
  exec_sql(ws->impl_->db, "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;");
  return ws;
}

Workspace::~Workspace() = default;

std::string Workspace::binary_path() const {
  return impl_->get_meta("binary_path");
}
Arch Workspace::arch() const {
  return impl_->get_meta("arch") == "x86" ? Arch::X86 : Arch::X86_64;
}
VA Workspace::image_base() const {
  return std::stoull(impl_->get_meta("image_base", "0"));
}
VA Workspace::entry_point() const {
  return std::stoull(impl_->get_meta("entry_point", "0"));
}
std::string Workspace::binary_sha256() const {
  return impl_->get_meta("sha256");
}

std::string Workspace::put_blob(const std::vector<uint8_t>& raw) {
  std::string h = Sha256::hash(raw.data(), raw.size());
  std::filesystem::path p = impl_->objects_dir / (h + ".zst");
  if (std::filesystem::exists(p)) {
    return h;
  }

  size_t bound = ZSTD_compressBound(raw.size());
  std::vector<uint8_t> compressed(bound);
  size_t csize = ZSTD_compress(compressed.data(), bound, raw.data(), raw.size(), 3);
  if (ZSTD_isError(csize)) {
    throw std::runtime_error(std::string("zstd compress failed: ") + ZSTD_getErrorName(csize));
  }
  compressed.resize(csize);

  static std::atomic<uint64_t> tmp_seq{0};
  std::filesystem::path tmp_path =
      impl_->objects_dir / (h + ".zst.tmp." + std::to_string(current_pid()) + "." + std::to_string(now_epoch_ms()) +
                            "." + std::to_string(++tmp_seq));
  {
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      throw std::runtime_error("Failed to create temp blob file: " + tmp_path.string());
    }
    if (!compressed.empty()) {
      ofs.write(reinterpret_cast<const char*>(compressed.data()), static_cast<std::streamsize>(compressed.size()));
    }
    ofs.flush();
    if (!ofs) {
      std::error_code ec;
      std::filesystem::remove(tmp_path, ec);
      throw std::runtime_error("Failed writing blob file: " + tmp_path.string());
    }
  }
  std::error_code rename_ec;
  std::filesystem::rename(tmp_path, p, rename_ec);
  if (rename_ec) {
    std::error_code rm_ec;
    std::filesystem::remove(tmp_path, rm_ec);
    if (!std::filesystem::exists(p)) {
      throw std::runtime_error("Failed to commit blob file: " + rename_ec.message());
    }
  }
  return h;
}

std::optional<std::vector<uint8_t>> Workspace::get_blob(const std::string& hash) const {
  if (hash.empty()) return std::nullopt;
  if (hash.size() != 64) {
    throw std::runtime_error("Invalid blob hash: " + hash);
  }
  for (char c : hash) {
    const bool is_hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    if (!is_hex) {
      throw std::runtime_error("Invalid blob hash: " + hash);
    }
  }
  std::filesystem::path p = impl_->objects_dir / (hash + ".zst");
  if (!std::filesystem::exists(p)) return std::nullopt;

  std::ifstream ifs(p, std::ios::binary | std::ios::ate);
  if (!ifs) {
    throw std::runtime_error("Failed to open blob: " + hash);
  }
  std::streamsize sz = ifs.tellg();
  if (sz < 0) {
    throw std::runtime_error("Failed to stat blob: " + hash);
  }
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> compressed(static_cast<size_t>(sz));
  if (sz > 0) {
    ifs.read(reinterpret_cast<char*>(compressed.data()), sz);
    if (ifs.gcount() != sz) {
      throw std::runtime_error("Truncated read for blob: " + hash);
    }
  }

  unsigned long long raw_sz = ZSTD_getFrameContentSize(compressed.data(), compressed.size());
  if (raw_sz == ZSTD_CONTENTSIZE_ERROR || raw_sz == ZSTD_CONTENTSIZE_UNKNOWN) {
    throw std::runtime_error("Corrupt zstd blob: " + hash);
  }
  std::vector<uint8_t> raw(static_cast<size_t>(raw_sz));
  size_t dsize = ZSTD_decompress(raw.data(), raw.size(), compressed.data(), compressed.size());
  if (ZSTD_isError(dsize)) {
    throw std::runtime_error(std::string("zstd decompress failed: ") + ZSTD_getErrorName(dsize));
  }
  return raw;
}

void Workspace::upsert_function(const FunctionInfo& fn) {
  StmtGuard g;
  prepare_sql(impl_->db, "INSERT OR REPLACE INTO functions(va, name, size_hint, source) VALUES(?, ?, ?, ?)", &g.stmt);
  sqlite3_bind_int64(g.stmt, 1, static_cast<sqlite3_int64>(fn.va));
  sqlite3_bind_text(g.stmt, 2, fn.name.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_bind_int64(g.stmt, 3, static_cast<sqlite3_int64>(fn.size_hint));
  sqlite3_bind_text(g.stmt, 4, fn.source.c_str(), -1, SQLITE_TRANSIENT);
  step_done(impl_->db, g.stmt);
}

std::vector<FunctionInfo> Workspace::list_functions() const {
  std::vector<FunctionInfo> out;
  StmtGuard g;
  prepare_sql(impl_->db, "SELECT va, name, size_hint, source FROM functions ORDER BY va", &g.stmt);
  while (sqlite3_step(g.stmt) == SQLITE_ROW) {
    FunctionInfo fn;
    fn.va = static_cast<VA>(sqlite3_column_int64(g.stmt, 0));
    fn.name = col_text(g.stmt, 1);
    fn.size_hint = static_cast<uint64_t>(sqlite3_column_int64(g.stmt, 2));
    fn.source = col_text(g.stmt, 3);
    out.push_back(std::move(fn));
  }
  return out;
}

std::optional<FunctionInfo> Workspace::get_function(VA va) const {
  StmtGuard g;
  prepare_sql(impl_->db, "SELECT va, name, size_hint, source FROM functions WHERE va = ?", &g.stmt);
  sqlite3_bind_int64(g.stmt, 1, static_cast<sqlite3_int64>(va));
  if (sqlite3_step(g.stmt) == SQLITE_ROW) {
    FunctionInfo fn;
    fn.va = static_cast<VA>(sqlite3_column_int64(g.stmt, 0));
    fn.name = col_text(g.stmt, 1);
    fn.size_hint = static_cast<uint64_t>(sqlite3_column_int64(g.stmt, 2));
    fn.source = col_text(g.stmt, 3);
    return fn;
  }
  return std::nullopt;
}

std::string Workspace::current_branch() const {
  return impl_->get_meta("current_branch", "main");
}
std::string Workspace::head_commit() const {
  return impl_->get_meta("head_commit");
}

std::vector<std::string> Workspace::list_branches() const {
  std::vector<std::string> out;
  StmtGuard g;
  prepare_sql(impl_->db, "SELECT name FROM branches ORDER BY name", &g.stmt);
  while (sqlite3_step(g.stmt) == SQLITE_ROW) {
    out.emplace_back(col_text(g.stmt, 0));
  }
  return out;
}

std::vector<ExperimentCommit> Workspace::history(size_t limit) const {
  std::vector<ExperimentCommit> out;
  StmtGuard g;
  prepare_sql(impl_->db,
              "SELECT id, parent_id, branch, message, timestamp, metrics_json FROM commits "
              "ORDER BY timestamp DESC LIMIT ?",
              &g.stmt);
  sqlite3_bind_int64(g.stmt, 1, static_cast<sqlite3_int64>(limit));
  while (sqlite3_step(g.stmt) == SQLITE_ROW) {
    ExperimentCommit c;
    c.id = col_text(g.stmt, 0);
    c.parent_id = col_text(g.stmt, 1);
    c.branch = col_text(g.stmt, 2);
    c.message = col_text(g.stmt, 3);
    c.timestamp = sqlite3_column_int64(g.stmt, 4);
    c.metrics_json = col_text(g.stmt, 5);
    out.push_back(std::move(c));
  }
  return out;
}

std::string Workspace::begin_experiment(const std::string& name) {
  std::string base_branch = current_branch();
  std::string base_commit = head_commit();
  std::string exp_branch = "exp/" + name;

  exec_sql(impl_->db, "BEGIN IMMEDIATE;");
  try {
    impl_->set_meta("active_exp_base_branch", base_branch);
    impl_->set_meta("active_exp_base_commit", base_commit);
    impl_->set_meta("current_branch", exp_branch);

    StmtGuard b;
    prepare_sql(impl_->db, "INSERT OR REPLACE INTO branches(name, commit_id) VALUES(?, ?)", &b.stmt);
    sqlite3_bind_text(b.stmt, 1, exp_branch.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(b.stmt, 2, base_commit.c_str(), -1, SQLITE_TRANSIENT);
    step_done(impl_->db, b.stmt);

    exec_sql(impl_->db, "DELETE FROM working_states;");
    exec_sql(impl_->db, "COMMIT;");
  } catch (...) {
    rollback_quietly(impl_->db);
    throw;
  }
  return exp_branch;
}

std::string Workspace::commit_experiment(const std::string& message, const std::string& metrics_json) {
  std::string parent_id = head_commit();
  std::string branch = current_branch();
  int64_t ts = now_epoch_ms();
  std::string commit_id =
      Sha256::hash(parent_id + ":" + branch + ":" + message + ":" + std::to_string(ts)).substr(0, 16);

  exec_sql(impl_->db, "BEGIN IMMEDIATE;");
  try {
    // 1. Insert commit record
    {
      StmtGuard g;
      prepare_sql(impl_->db,
                  "INSERT INTO commits(id, parent_id, branch, message, timestamp, metrics_json) "
                  "VALUES(?, ?, ?, ?, ?, ?)",
                  &g.stmt);
      sqlite3_bind_text(g.stmt, 1, commit_id.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_text(g.stmt, 2, parent_id.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_text(g.stmt, 3, branch.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_text(g.stmt, 4, message.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_int64(g.stmt, 5, ts);
      sqlite3_bind_text(g.stmt, 6, metrics_json.c_str(), -1, SQLITE_TRANSIENT);
      step_done(impl_->db, g.stmt);
    }

    // 2. Copy parent's function_states to new commit
    {
      StmtGuard g;
      prepare_sql(impl_->db,
                  "INSERT INTO function_states(commit_id, va, ir_blob_hash, overlay_blob_hash, "
                  "blocks, insns, allocas, loads, stores, intrinsics, indirect_brs) "
                  "SELECT ?, va, ir_blob_hash, overlay_blob_hash, "
                  "blocks, insns, allocas, loads, stores, intrinsics, indirect_brs "
                  "FROM function_states WHERE commit_id = ?",
                  &g.stmt);
      sqlite3_bind_text(g.stmt, 1, commit_id.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_text(g.stmt, 2, parent_id.c_str(), -1, SQLITE_TRANSIENT);
      step_done(impl_->db, g.stmt);
    }

    // 3. Apply working_states overrides onto new commit
    {
      StmtGuard g;
      prepare_sql(impl_->db,
                  "INSERT OR REPLACE INTO function_states(commit_id, va, ir_blob_hash, overlay_blob_hash, "
                  "blocks, insns, allocas, loads, stores, intrinsics, indirect_brs) "
                  "SELECT ?, va, ir_blob_hash, overlay_blob_hash, "
                  "blocks, insns, allocas, loads, stores, intrinsics, indirect_brs "
                  "FROM working_states",
                  &g.stmt);
      sqlite3_bind_text(g.stmt, 1, commit_id.c_str(), -1, SQLITE_TRANSIENT);
      step_done(impl_->db, g.stmt);
    }

    // 4. Advance branch pointer (and fast-forward base branch if inside an experiment)
    {
      StmtGuard g;
      prepare_sql(impl_->db, "INSERT OR REPLACE INTO branches(name, commit_id) VALUES(?, ?)", &g.stmt);
      sqlite3_bind_text(g.stmt, 1, branch.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_text(g.stmt, 2, commit_id.c_str(), -1, SQLITE_TRANSIENT);
      step_done(impl_->db, g.stmt);
    }

    std::string base_branch = impl_->get_meta("active_exp_base_branch");
    if (!base_branch.empty()) {
      StmtGuard g;
      prepare_sql(impl_->db, "INSERT OR REPLACE INTO branches(name, commit_id) VALUES(?, ?)", &g.stmt);
      sqlite3_bind_text(g.stmt, 1, base_branch.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_text(g.stmt, 2, commit_id.c_str(), -1, SQLITE_TRANSIENT);
      step_done(impl_->db, g.stmt);

      impl_->set_meta("current_branch", base_branch);
      impl_->set_meta("active_exp_base_branch", "");
      impl_->set_meta("active_exp_base_commit", "");
    }

    impl_->set_meta("head_commit", commit_id);
    exec_sql(impl_->db, "DELETE FROM working_states;");
    exec_sql(impl_->db, "COMMIT;");
  } catch (...) {
    rollback_quietly(impl_->db);
    throw;
  }
  return commit_id;
}

void Workspace::rollback_experiment() {
  exec_sql(impl_->db, "BEGIN IMMEDIATE;");
  try {
    exec_sql(impl_->db, "DELETE FROM working_states;");
    std::string base_branch = impl_->get_meta("active_exp_base_branch");
    std::string base_commit = impl_->get_meta("active_exp_base_commit");
    if (!base_branch.empty() && !base_commit.empty()) {
      impl_->set_meta("current_branch", base_branch);
      impl_->set_meta("head_commit", base_commit);
      impl_->set_meta("active_exp_base_branch", "");
      impl_->set_meta("active_exp_base_commit", "");
    }
    exec_sql(impl_->db, "COMMIT;");
  } catch (...) {
    rollback_quietly(impl_->db);
    throw;
  }
}

void Workspace::checkout(const std::string& ref) {
  std::string cid = impl_->resolve_ref(ref);
  exec_sql(impl_->db, "BEGIN IMMEDIATE;");
  try {
    exec_sql(impl_->db, "DELETE FROM working_states;");
    // Check if ref is a branch name
    StmtGuard g;
    prepare_sql(impl_->db, "SELECT name FROM branches WHERE name = ?", &g.stmt);
    sqlite3_bind_text(g.stmt, 1, ref.c_str(), -1, SQLITE_TRANSIENT);
    if (sqlite3_step(g.stmt) == SQLITE_ROW) {
      impl_->set_meta("current_branch", ref);
    } else {
      impl_->set_meta("current_branch", "detached");
    }
    impl_->set_meta("head_commit", cid);
    impl_->set_meta("active_exp_base_branch", "");
    impl_->set_meta("active_exp_base_commit", "");
    exec_sql(impl_->db, "COMMIT;");
  } catch (...) {
    rollback_quietly(impl_->db);
    throw;
  }
}

void Workspace::save_function_ir(VA va, const std::vector<uint8_t>& bitcode, const IRMetrics& metrics) {
  std::string ir_hash = put_blob(bitcode);

  exec_sql(impl_->db, "BEGIN IMMEDIATE;");
  try {
    // Preserve any existing overlay hash for this va in working_states or HEAD
    std::string ov_hash;
    {
      StmtGuard g;
      prepare_sql(impl_->db, "SELECT overlay_blob_hash FROM working_states WHERE va = ?", &g.stmt);
      sqlite3_bind_int64(g.stmt, 1, static_cast<sqlite3_int64>(va));
      if (sqlite3_step(g.stmt) == SQLITE_ROW) {
        ov_hash = col_text(g.stmt, 0);
      }
    }
    if (ov_hash.empty()) {
      StmtGuard g;
      std::string head = head_commit();
      prepare_sql(impl_->db, "SELECT overlay_blob_hash FROM function_states WHERE commit_id = ? AND va = ?", &g.stmt);
      sqlite3_bind_text(g.stmt, 1, head.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_int64(g.stmt, 2, static_cast<sqlite3_int64>(va));
      if (sqlite3_step(g.stmt) == SQLITE_ROW) {
        ov_hash = col_text(g.stmt, 0);
      }
    }

    StmtGuard g;
    prepare_sql(impl_->db,
                "INSERT OR REPLACE INTO working_states(va, ir_blob_hash, overlay_blob_hash, "
                "blocks, insns, allocas, loads, stores, intrinsics, indirect_brs) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                &g.stmt);
    sqlite3_bind_int64(g.stmt, 1, static_cast<sqlite3_int64>(va));
    sqlite3_bind_text(g.stmt, 2, ir_hash.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(g.stmt, 3, ov_hash.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(g.stmt, 4, static_cast<int>(metrics.block_count));
    sqlite3_bind_int(g.stmt, 5, static_cast<int>(metrics.insn_count));
    sqlite3_bind_int(g.stmt, 6, static_cast<int>(metrics.alloca_count));
    sqlite3_bind_int(g.stmt, 7, static_cast<int>(metrics.load_count));
    sqlite3_bind_int(g.stmt, 8, static_cast<int>(metrics.store_count));
    sqlite3_bind_int(g.stmt, 9, static_cast<int>(metrics.intrinsic_count));
    sqlite3_bind_int(g.stmt, 10, static_cast<int>(metrics.indirect_br_count));
    step_done(impl_->db, g.stmt);
    exec_sql(impl_->db, "COMMIT;");
  } catch (...) {
    rollback_quietly(impl_->db);
    throw;
  }
}

std::optional<std::vector<uint8_t>> Workspace::load_function_ir(VA va, const std::string& commit_ref) const {
  std::string hash;
  if (commit_ref.empty()) {
    StmtGuard g;
    prepare_sql(impl_->db, "SELECT ir_blob_hash FROM working_states WHERE va = ?", &g.stmt);
    sqlite3_bind_int64(g.stmt, 1, static_cast<sqlite3_int64>(va));
    if (sqlite3_step(g.stmt) == SQLITE_ROW) {
      hash = col_text(g.stmt, 0);
    }
  }
  if (hash.empty()) {
    std::string cid = impl_->resolve_ref(commit_ref);
    StmtGuard g;
    prepare_sql(impl_->db, "SELECT ir_blob_hash FROM function_states WHERE commit_id = ? AND va = ?", &g.stmt);
    sqlite3_bind_text(g.stmt, 1, cid.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(g.stmt, 2, static_cast<sqlite3_int64>(va));
    if (sqlite3_step(g.stmt) == SQLITE_ROW) {
      hash = col_text(g.stmt, 0);
    }
  }
  if (hash.empty()) return std::nullopt;
  return get_blob(hash);
}

std::optional<IRMetrics> Workspace::load_function_metrics(VA va, const std::string& commit_ref) const {
  auto read_row = [](sqlite3_stmt* st) {
    IRMetrics m;
    m.block_count = static_cast<uint32_t>(sqlite3_column_int(st, 0));
    m.insn_count = static_cast<uint32_t>(sqlite3_column_int(st, 1));
    m.alloca_count = static_cast<uint32_t>(sqlite3_column_int(st, 2));
    m.load_count = static_cast<uint32_t>(sqlite3_column_int(st, 3));
    m.store_count = static_cast<uint32_t>(sqlite3_column_int(st, 4));
    m.intrinsic_count = static_cast<uint32_t>(sqlite3_column_int(st, 5));
    m.indirect_br_count = static_cast<uint32_t>(sqlite3_column_int(st, 6));
    return m;
  };

  if (commit_ref.empty()) {
    StmtGuard g;
    prepare_sql(impl_->db,
                "SELECT blocks, insns, allocas, loads, stores, intrinsics, indirect_brs "
                "FROM working_states WHERE va = ?",
                &g.stmt);
    sqlite3_bind_int64(g.stmt, 1, static_cast<sqlite3_int64>(va));
    if (sqlite3_step(g.stmt) == SQLITE_ROW) return read_row(g.stmt);
  }
  std::string cid = impl_->resolve_ref(commit_ref);
  StmtGuard g;
  prepare_sql(impl_->db,
              "SELECT blocks, insns, allocas, loads, stores, intrinsics, indirect_brs "
              "FROM function_states WHERE commit_id = ? AND va = ?",
              &g.stmt);
  sqlite3_bind_text(g.stmt, 1, cid.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_bind_int64(g.stmt, 2, static_cast<sqlite3_int64>(va));
  if (sqlite3_step(g.stmt) == SQLITE_ROW) return read_row(g.stmt);
  return std::nullopt;
}

void Workspace::save_function_overlay(VA va, const OverlayMap& overlay) {
  std::string ov_hash = put_blob(overlay.serialize());

  exec_sql(impl_->db, "BEGIN IMMEDIATE;");
  try {
    std::string ir_hash;
    IRMetrics m{};
    {
      StmtGuard g;
      prepare_sql(impl_->db,
                  "SELECT ir_blob_hash, blocks, insns, allocas, loads, stores, intrinsics, indirect_brs "
                  "FROM working_states WHERE va = ?",
                  &g.stmt);
      sqlite3_bind_int64(g.stmt, 1, static_cast<sqlite3_int64>(va));
      if (sqlite3_step(g.stmt) == SQLITE_ROW) {
        ir_hash = col_text(g.stmt, 0);
        m.block_count = static_cast<uint32_t>(sqlite3_column_int(g.stmt, 1));
        m.insn_count = static_cast<uint32_t>(sqlite3_column_int(g.stmt, 2));
        m.alloca_count = static_cast<uint32_t>(sqlite3_column_int(g.stmt, 3));
        m.load_count = static_cast<uint32_t>(sqlite3_column_int(g.stmt, 4));
        m.store_count = static_cast<uint32_t>(sqlite3_column_int(g.stmt, 5));
        m.intrinsic_count = static_cast<uint32_t>(sqlite3_column_int(g.stmt, 6));
        m.indirect_br_count = static_cast<uint32_t>(sqlite3_column_int(g.stmt, 7));
      }
    }
    if (ir_hash.empty()) {
      std::string head = head_commit();
      StmtGuard g;
      prepare_sql(impl_->db,
                  "SELECT ir_blob_hash, blocks, insns, allocas, loads, stores, intrinsics, indirect_brs "
                  "FROM function_states WHERE commit_id = ? AND va = ?",
                  &g.stmt);
      sqlite3_bind_text(g.stmt, 1, head.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_int64(g.stmt, 2, static_cast<sqlite3_int64>(va));
      if (sqlite3_step(g.stmt) == SQLITE_ROW) {
        ir_hash = col_text(g.stmt, 0);
        m.block_count = static_cast<uint32_t>(sqlite3_column_int(g.stmt, 1));
        m.insn_count = static_cast<uint32_t>(sqlite3_column_int(g.stmt, 2));
        m.alloca_count = static_cast<uint32_t>(sqlite3_column_int(g.stmt, 3));
        m.load_count = static_cast<uint32_t>(sqlite3_column_int(g.stmt, 4));
        m.store_count = static_cast<uint32_t>(sqlite3_column_int(g.stmt, 5));
        m.intrinsic_count = static_cast<uint32_t>(sqlite3_column_int(g.stmt, 6));
        m.indirect_br_count = static_cast<uint32_t>(sqlite3_column_int(g.stmt, 7));
      }
    }

    StmtGuard g;
    prepare_sql(impl_->db,
                "INSERT OR REPLACE INTO working_states(va, ir_blob_hash, overlay_blob_hash, "
                "blocks, insns, allocas, loads, stores, intrinsics, indirect_brs) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                &g.stmt);
    sqlite3_bind_int64(g.stmt, 1, static_cast<sqlite3_int64>(va));
    sqlite3_bind_text(g.stmt, 2, ir_hash.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(g.stmt, 3, ov_hash.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(g.stmt, 4, static_cast<int>(m.block_count));
    sqlite3_bind_int(g.stmt, 5, static_cast<int>(m.insn_count));
    sqlite3_bind_int(g.stmt, 6, static_cast<int>(m.alloca_count));
    sqlite3_bind_int(g.stmt, 7, static_cast<int>(m.load_count));
    sqlite3_bind_int(g.stmt, 8, static_cast<int>(m.store_count));
    sqlite3_bind_int(g.stmt, 9, static_cast<int>(m.intrinsic_count));
    sqlite3_bind_int(g.stmt, 10, static_cast<int>(m.indirect_br_count));
    step_done(impl_->db, g.stmt);
    exec_sql(impl_->db, "COMMIT;");
  } catch (...) {
    rollback_quietly(impl_->db);
    throw;
  }
}

std::optional<OverlayMap> Workspace::load_function_overlay(VA va, const std::string& commit_ref) const {
  std::string hash;
  if (commit_ref.empty()) {
    StmtGuard g;
    prepare_sql(impl_->db, "SELECT overlay_blob_hash FROM working_states WHERE va = ?", &g.stmt);
    sqlite3_bind_int64(g.stmt, 1, static_cast<sqlite3_int64>(va));
    if (sqlite3_step(g.stmt) == SQLITE_ROW) {
      hash = col_text(g.stmt, 0);
    }
  }
  if (hash.empty()) {
    std::string cid = impl_->resolve_ref(commit_ref);
    StmtGuard g;
    prepare_sql(impl_->db, "SELECT overlay_blob_hash FROM function_states WHERE commit_id = ? AND va = ?", &g.stmt);
    sqlite3_bind_text(g.stmt, 1, cid.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(g.stmt, 2, static_cast<sqlite3_int64>(va));
    if (sqlite3_step(g.stmt) == SQLITE_ROW) {
      hash = col_text(g.stmt, 0);
    }
  }
  if (hash.empty()) return std::nullopt;
  auto blob = get_blob(hash);
  if (!blob) return std::nullopt;
  return OverlayMap::deserialize(*blob);
}

ExperimentDiff Workspace::diff_function(VA va, const std::string& from_ref, const std::string& to_ref) const {
  ExperimentDiff d;
  d.from_commit = impl_->resolve_ref(from_ref);
  d.to_commit = to_ref.empty() ? "WORKING" : impl_->resolve_ref(to_ref);
  d.function_va = va;

  auto a = load_function_metrics(va, from_ref);
  auto b = load_function_metrics(va, to_ref);
  IRMetrics ma = a.value_or(IRMetrics{});
  IRMetrics mb = b.value_or(IRMetrics{});

  d.blocks_delta = static_cast<int32_t>(mb.block_count) - static_cast<int32_t>(ma.block_count);
  d.insns_delta = static_cast<int32_t>(mb.insn_count) - static_cast<int32_t>(ma.insn_count);
  d.indirect_br_delta = static_cast<int32_t>(mb.indirect_br_count) - static_cast<int32_t>(ma.indirect_br_count);
  d.insns_ratio = ma.insn_count > 0 ? static_cast<double>(mb.insn_count) / static_cast<double>(ma.insn_count) : 1.0;
  return d;
}

}  // namespace karyo
