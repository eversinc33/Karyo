#pragma once

#include <karyo/overlay.hpp>
#include <karyo/types.hpp>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace karyo {

/// Persistent local workspace (`target.karyo/`) backed by SQLite3 + zstd content-addressed store.
/// Supports Git-style transactional experiments (checkpoint, commit, rollback, branch, diff).
class Workspace {
 public:
  static std::unique_ptr<Workspace> create(const std::string& workspace_dir,
                                           const std::string& binary_path,
                                           Arch arch, VA image_base, VA entry_point,
                                           const std::string& sha256);
  static std::unique_ptr<Workspace> open(const std::string& workspace_dir);
  ~Workspace();

  Workspace(const Workspace&) = delete;
  Workspace& operator=(const Workspace&) = delete;

  const std::string& dir() const { return dir_; }
  std::string binary_path() const;
  Arch arch() const;
  VA image_base() const;
  VA entry_point() const;
  std::string binary_sha256() const;

  // Content-addressed zstd blob store
  std::string put_blob(const std::vector<uint8_t>& raw);
  std::optional<std::vector<uint8_t>> get_blob(const std::string& hash) const;

  // Function registry
  void upsert_function(const FunctionInfo& fn);
  std::vector<FunctionInfo> list_functions() const;
  std::optional<FunctionInfo> get_function(VA va) const;

  // Experiment DAG & state snapshots
  std::string current_branch() const;
  std::string head_commit() const;
  std::vector<std::string> list_branches() const;
  std::vector<ExperimentCommit> history(size_t limit = 50) const;

  /// Begins an experimental session by creating a temporary branch/savepoint from HEAD.
  /// Returns the new experiment branch name.
  std::string begin_experiment(const std::string& name);

  /// Commits staged function states (IR, overlays, metrics) to the current branch,
  /// optionally fast-forwarding parent branch if inside an experiment.
  std::string commit_experiment(const std::string& message,
                                const std::string& metrics_json = "{}");

  /// Aborts/rolls back the active experiment back to its base branch & commit.
  void rollback_experiment();

  /// Checks out a branch name or commit id.
  void checkout(const std::string& ref);

  // Per-function versioned artifacts (scoped to current commit / working state)
  void save_function_ir(VA va, const std::vector<uint8_t>& bitcode, const IRMetrics& metrics);
  std::optional<std::vector<uint8_t>> load_function_ir(VA va,
                                                       const std::string& commit_ref = "") const;
  std::optional<IRMetrics> load_function_metrics(VA va,
                                                 const std::string& commit_ref = "") const;

  void save_function_overlay(VA va, const OverlayMap& overlay);
  std::optional<OverlayMap> load_function_overlay(VA va,
                                                  const std::string& commit_ref = "") const;

  ExperimentDiff diff_function(VA va, const std::string& from_ref,
                               const std::string& to_ref = "") const;

 private:
  Workspace() = default;
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::string dir_;
};

}  // namespace karyo
