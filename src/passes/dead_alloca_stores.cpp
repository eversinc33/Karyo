#include <karyo/alloca_analysis.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace karyo::passes {

uint32_t eliminate_dead_alloca_stores(llvm::Module& mod) {
  const llvm::DataLayout& dl = mod.getDataLayout();
  if (!dl.isLittleEndian()) return 0;

  constexpr size_t kMaxTrackedBytes = 16384;
  struct DeadByteState {
    bool all_dead = false;
    std::unordered_set<int64_t> bytes;

    void mark_all_live() {
      all_dead = false;
      bytes.clear();
    }
    void mark_all_dead() {
      all_dead = true;
      bytes.clear();
    }
    bool is_range_all_dead(int64_t off, uint64_t len) const {
      if (len == 0) return true;
      if (all_dead) {
        if (bytes.empty()) return true;
        for (uint64_t k = 0; k < len; ++k) {
          if (bytes.contains(off + static_cast<int64_t>(k))) return false;
        }
        return true;
      }
      for (uint64_t k = 0; k < len; ++k) {
        if (!bytes.contains(off + static_cast<int64_t>(k))) return false;
      }
      return true;
    }
    void mark_range_dead(int64_t off, uint64_t len) {
      if (all_dead) {
        if (bytes.empty()) return;
        for (uint64_t k = 0; k < len; ++k) {
          bytes.erase(off + static_cast<int64_t>(k));
        }
      } else {
        if (bytes.size() >= kMaxTrackedBytes) return;
        for (uint64_t k = 0; k < len; ++k) {
          bytes.insert(off + static_cast<int64_t>(k));
          if (bytes.size() >= kMaxTrackedBytes) break;
        }
      }
    }
    void mark_range_live(int64_t off, uint64_t len) {
      if (all_dead) {
        if (bytes.size() + len > kMaxTrackedBytes) {
          mark_all_live();
          return;
        }
        for (uint64_t k = 0; k < len; ++k) {
          bytes.insert(off + static_cast<int64_t>(k));
        }
      } else {
        for (uint64_t k = 0; k < len; ++k) {
          bytes.erase(off + static_cast<int64_t>(k));
        }
      }
    }
    void intersect_with(const DeadByteState& other) {
      if (other.all_dead) {
        if (all_dead) {
          if (bytes.size() + other.bytes.size() > kMaxTrackedBytes) {
            mark_all_live();
            return;
          }
          bytes.insert(other.bytes.begin(), other.bytes.end());
        } else {
          for (int64_t live_b : other.bytes) {
            bytes.erase(live_b);
          }
        }
        return;
      }
      if (all_dead) {
        std::unordered_set<int64_t> next;
        for (int64_t db : other.bytes) {
          if (!bytes.contains(db)) next.insert(db);
        }
        all_dead = false;
        bytes = std::move(next);
        return;
      }
      for (auto it = bytes.begin(); it != bytes.end();) {
        if (!other.bytes.contains(*it)) {
          it = bytes.erase(it);
        } else {
          ++it;
        }
      }
    }
  };

  uint32_t eliminated = 0;
  for (llvm::Function& fn : mod) {
    if (fn.isDeclaration() || fn.empty()) continue;

    ir::TrackedAllocasContext tctx;
    tctx.collect(fn, dl);
    if (tctx.tracked.empty()) continue;

    llvm::DominatorTree DT(fn);
    llvm::DenseMap<const llvm::AllocaInst*, bool> lifetime_cache;
    using BlockDeadMap = std::unordered_map<llvm::AllocaInst*, DeadByteState>;
    llvm::DenseMap<llvm::BasicBlock*, BlockDeadMap> entry_states;
    llvm::DenseSet<llvm::BasicBlock*> visited_bbs;

    for (llvm::BasicBlock* bbp : llvm::post_order(&fn)) {
      llvm::BasicBlock& bb = *bbp;
      BlockDeadMap state;
      const llvm::Instruction* term = bb.getTerminator();
      if (llvm::isa_and_nonnull<llvm::ReturnInst>(term)) {
        for (llvm::AllocaInst* ai : tctx.ordered) {
          state[ai].mark_all_dead();
        }
      } else if (term && !llvm::isa<llvm::UnreachableInst>(term)) {
        llvm::SmallVector<llvm::BasicBlock*, 8> succs(llvm::succ_begin(&bb), llvm::succ_end(&bb));
        bool can_join = !succs.empty() && succs.size() <= 8;
        if (can_join) {
          for (llvm::BasicBlock* sbb : succs) {
            if (!visited_bbs.contains(sbb)) {
              can_join = false;
              break;
            }
          }
        }
        if (can_join) {
          auto it0 = entry_states.find(succs[0]);
          if (it0 != entry_states.end()) {
            for (const auto& [ai, d0] : it0->second) {
              if (!d0.all_dead && d0.bytes.empty()) continue;
              DeadByteState joined = d0;
              bool ok = true;
              for (size_t si = 1; si < succs.size(); ++si) {
                auto sits = entry_states.find(succs[si]);
                if (sits == entry_states.end()) {
                  ok = false;
                  break;
                }
                auto ait = sits->second.find(ai);
                if (ait == sits->second.end()) {
                  ok = false;
                  break;
                }
                joined.intersect_with(ait->second);
                if (!joined.all_dead && joined.bytes.empty()) {
                  ok = false;
                  break;
                }
              }
              if (ok) state.emplace(ai, std::move(joined));
            }
          }
        }
      }

      std::vector<llvm::Instruction*> insts;
      insts.reserve(bb.size());
      for (llvm::Instruction& inst : bb) {
        insts.push_back(&inst);
      }

      auto compute_first_idx = [&](const auto& on_entry_map, const auto& inst_map) {
        std::unordered_map<llvm::AllocaInst*, size_t> first_idx;
        for (llvm::AllocaInst* ai : tctx.ordered) {
          auto oit = on_entry_map.find(ai);
          if (oit != on_entry_map.end() && oit->second.contains(&bb)) {
            first_idx[ai] = 0;
            continue;
          }
          auto eit = inst_map.find(ai);
          if (eit == inst_map.end() || eit->second.empty()) continue;
          for (size_t idx = 0; idx < insts.size(); ++idx) {
            if (eit->second.contains(insts[idx])) {
              first_idx[ai] = idx;
              break;
            }
          }
        }
        return first_idx;
      };
      std::unordered_map<llvm::AllocaInst*, size_t> first_esc_idx =
          compute_first_idx(tctx.escaped_on_entry, tctx.escapes);
      std::unordered_map<llvm::AllocaInst*, size_t> first_mem_esc_idx =
          compute_first_idx(tctx.mem_escaped_on_entry, tctx.mem_escapes);
      std::unordered_map<llvm::AllocaInst*, size_t> first_bits_exposed_idx =
          compute_first_idx(tctx.bits_exposed_on_entry, tctx.bits_exposed_escapes);

      auto mark_escaped_all = [&](size_t idx) {
        for (const auto& [ai, esc_i] : first_esc_idx) {
          if (idx >= esc_i) state[ai].mark_all_live();
        }
      };
      auto mark_escaped_if_aliases = [&](llvm::Value* ptr, size_t idx) {
        for (const auto& [ai, esc_i] : first_esc_idx) {
          if (idx >= esc_i) {
            auto bit = first_bits_exposed_idx.find(ai);
            const bool exposed = (bit != first_bits_exposed_idx.end() && idx >= bit->second);
            auto mit = first_mem_esc_idx.find(ai);
            const bool mem_esc = (mit != first_mem_esc_idx.end() && idx >= mit->second);
            if (ir::ptr_may_alias_escaped_alloca(ptr, ai, dl, exposed, mem_esc)) {
              state[ai].mark_all_live();
            }
          }
        }
      };
      auto mark_ptr_read_barrier = [&](llvm::Instruction* ctx_inst, llvm::Value* ptr, llvm::Value* len_v, size_t idx) {
        auto* len_ci = llvm::dyn_cast_or_null<llvm::ConstantInt>(len_v);
        const bool has_valid_len = len_ci && len_ci->getValue().getActiveBits() <= 64 && len_ci->getZExtValue() <= 4096;
        llvm::AllocaInst* ai = nullptr;
        int64_t off = 0;
        if (tctx.resolve_ptr(ptr, dl, ai, off)) {
          if (has_valid_len && ir::alloca_range_in_index_bounds(ai, off, len_ci->getZExtValue(), dl)) {
            state[ai].mark_range_live(off, len_ci->getZExtValue());
          } else {
            state[ai].mark_all_live();
          }
          return;
        }
        llvm::SmallVector<std::pair<llvm::AllocaInst*, int64_t>, 4> targets;
        if (ir::collect_bounded_ptr_targets(ptr, dl, tctx, targets, /*extra_off=*/0, /*depth=*/0, &DT)) {
          for (const auto& [tai, toff] : targets) {
            if (has_valid_len && ir::alloca_range_in_index_bounds(tai, toff, len_ci->getZExtValue(), dl)) {
              state[tai].mark_range_live(toff, len_ci->getZExtValue());
            } else {
              state[tai].mark_all_live();
            }
          }
          return;
        }
        if (auto* uai = tctx.find_underlying(ptr)) {
          int64_t lo = 0;
          int64_t hi_excl = 0;
          if (has_valid_len && len_ci->getZExtValue() > 0 &&
              ir::resolve_alloca_gep_byte_range(ptr, uai, dl, len_ci->getZExtValue(), lo, hi_excl, &bb) &&
              static_cast<uint64_t>(hi_excl - lo) <= 4096) {
            if (lo < hi_excl) {
              state[uai].mark_range_live(lo, static_cast<uint64_t>(hi_excl - lo));
            }
          } else {
            state[uai].mark_all_live();
          }
          return;
        }
        if (has_valid_len && len_ci->getZExtValue() > 0) {
          if (auto proven = ir::resolve_proven_as1_alloca_byte_range(ptr, len_ci->getZExtValue(), tctx, dl, ctx_inst,
                                                                     &DT, &lifetime_cache)) {
            if (static_cast<uint64_t>(proven->hi_excl - proven->lo) <= 4096) {
              state[proven->ai].mark_range_live(proven->lo, static_cast<uint64_t>(proven->hi_excl - proven->lo));
            } else {
              state[proven->ai].mark_all_live();
            }
            return;
          }
        }
        mark_escaped_if_aliases(ptr, idx);
      };

      std::vector<llvm::Instruction*> to_erase;
      for (size_t idx = insts.size(); idx-- > 0;) {
        llvm::Instruction* inst = insts[idx];

        if (auto* si = llvm::dyn_cast<llvm::StoreInst>(inst)) {
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (!tctx.resolve_ptr(si->getPointerOperand(), dl, ai, off)) {
            if (si->isAtomic()) {
              llvm::SmallVector<std::pair<llvm::AllocaInst*, int64_t>, 4> targets;
              if (ir::collect_bounded_ptr_targets(si->getPointerOperand(), dl, tctx, targets, /*extra_off=*/0,
                                                  /*depth=*/0, &DT)) {
                for (const auto& [tai, toff] : targets) {
                  state[tai].mark_all_live();
                }
              } else if (auto* uai = tctx.find_underlying(si->getPointerOperand())) {
                state[uai].mark_all_live();
              } else {
                mark_escaped_if_aliases(si->getPointerOperand(), idx);
              }
            }
          } else if (si->isVolatile() || si->isAtomic()) {
            if (si->isAtomic()) state[ai].mark_all_live();
          } else {
            unsigned w = ir::alloca_access_bytes(si->getValueOperand()->getType(), dl, 128);
            if (off >= 0 && w > 0 && off <= std::numeric_limits<int64_t>::max() - static_cast<int64_t>(w)) {
              DeadByteState& dst = state[ai];
              if (dst.is_range_all_dead(off, w)) {
                to_erase.push_back(si);
                ++eliminated;
              } else {
                dst.mark_range_dead(off, w);
              }
            } else {
              state[ai].mark_all_live();
            }
          }
        } else if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(inst)) {
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (tctx.resolve_ptr(msi->getRawDest(), dl, ai, off) && !msi->isVolatile()) {
            auto* clen = llvm::dyn_cast<llvm::ConstantInt>(msi->getLength());
            if (clen && off >= 0 && clen->getValue().getActiveBits() <= 64 && clen->getZExtValue() <= 4096) {
              uint64_t len = clen->getZExtValue();
              if (len <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - static_cast<uint64_t>(off)) {
                DeadByteState& dst = state[ai];
                if (dst.is_range_all_dead(off, len)) {
                  to_erase.push_back(msi);
                  ++eliminated;
                } else {
                  dst.mark_range_dead(off, len);
                }
              }
            }
          }
        } else if (auto* li = llvm::dyn_cast<llvm::LoadInst>(inst)) {
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (tctx.resolve_ptr(li->getPointerOperand(), dl, ai, off)) {
            if (li->isVolatile() || li->isAtomic()) {
              state[ai].mark_all_live();
            } else {
              unsigned w = ir::alloca_access_bytes(li->getType(), dl, 4096);
              if (w > 0 && ir::alloca_range_in_index_bounds(ai, off, w, dl)) {
                state[ai].mark_range_live(off, w);
              } else {
                state[ai].mark_all_live();
              }
            }
          } else {
            llvm::SmallVector<std::pair<llvm::AllocaInst*, int64_t>, 4> targets;
            const unsigned w =
                (li->isVolatile() || li->isAtomic()) ? 0 : ir::alloca_access_bytes(li->getType(), dl, 4096);
            if (ir::collect_bounded_ptr_targets(li->getPointerOperand(), dl, tctx, targets, /*extra_off=*/0,
                                                /*depth=*/0, &DT)) {
              for (const auto& [tai, toff] : targets) {
                if (w > 0 && ir::alloca_range_in_index_bounds(tai, toff, w, dl)) {
                  state[tai].mark_range_live(toff, w);
                } else {
                  state[tai].mark_all_live();
                }
              }
            } else if (auto* uai = tctx.find_underlying(li->getPointerOperand())) {
              int64_t lo = 0;
              int64_t hi_excl = 0;
              if (w > 0 && ir::resolve_alloca_gep_byte_range(li->getPointerOperand(), uai, dl, w, lo, hi_excl, &bb) &&
                  static_cast<uint64_t>(hi_excl - lo) <= 4096) {
                if (lo < hi_excl) {
                  state[uai].mark_range_live(lo, static_cast<uint64_t>(hi_excl - lo));
                }
              } else {
                state[uai].mark_all_live();
              }
            } else if (w > 0 && li->getPointerAddressSpace() == kTargetAS) {
              if (auto proven = ir::resolve_proven_as1_alloca_byte_range(li->getPointerOperand(), w, tctx, dl, li, &DT,
                                                                         &lifetime_cache)) {
                if (static_cast<uint64_t>(proven->hi_excl - proven->lo) <= 4096) {
                  state[proven->ai].mark_range_live(proven->lo, static_cast<uint64_t>(proven->hi_excl - proven->lo));
                } else {
                  state[proven->ai].mark_all_live();
                }
              } else {
                mark_escaped_if_aliases(li->getPointerOperand(), idx);
              }
            } else {
              mark_escaped_if_aliases(li->getPointerOperand(), idx);
            }
          }
        } else if (auto* mti = llvm::dyn_cast<llvm::MemTransferInst>(inst)) {
          if (mti->isVolatile()) {
            if (auto* dai = tctx.find_underlying(mti->getRawDest())) state[dai].mark_all_live();
            if (auto* sai = tctx.find_underlying(mti->getRawSource())) state[sai].mark_all_live();
            mark_escaped_all(idx);
          } else {
            mark_ptr_read_barrier(mti, mti->getRawSource(), mti->getLength(), idx);
          }
        } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(inst)) {
          if (auto* uai = tctx.find_underlying(rmw->getPointerOperand())) {
            state[uai].mark_all_live();
          } else {
            mark_escaped_if_aliases(rmw->getPointerOperand(), idx);
          }
        } else if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(inst)) {
          if (auto* uai = tctx.find_underlying(cx->getPointerOperand())) {
            state[uai].mark_all_live();
          } else {
            mark_escaped_if_aliases(cx->getPointerOperand(), idx);
          }
        } else if (llvm::isa<llvm::FenceInst>(inst)) {
          mark_escaped_all(idx);
        } else if (auto* cb = llvm::dyn_cast<llvm::CallBase>(inst)) {
          auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb);
          if (ii && (ii->getIntrinsicID() == llvm::Intrinsic::lifetime_start ||
                     ii->getIntrinsicID() == llvm::Intrinsic::lifetime_end)) {
            continue;
          }
          llvm::Function* cal_f = cb->getCalledFunction();
          if (cal_f && cal_f->getName() == intrinsics::kClobberRange && cb->arg_size() >= 2) {
            mark_ptr_read_barrier(cb, cb->getArgOperand(0), cb->getArgOperand(1), idx);
          } else if (cb->mayReadFromMemory() && !cb->onlyAccessesInaccessibleMemory()) {
            for (const llvm::Use& arg : cb->args()) {
              if (auto* uai = tctx.find_underlying(arg.get())) {
                state[uai].mark_all_live();
              }
            }
            mark_escaped_all(idx);
          }
        }

        // If `inst` itself escapes `ai`, all stores above `inst` are live up to `inst`
        // (`ret` ends `ai`'s lifetime and cannot read stack bytes afterward).
        if (!llvm::isa<llvm::ReturnInst>(inst)) {
          for (const auto& [ai, eset] : tctx.escapes) {
            if (eset.contains(inst)) {
              state[ai].mark_all_live();
            }
          }
        }
      }

      for (llvm::Instruction* di : to_erase) {
        di->eraseFromParent();
      }
      if (!state.empty()) {
        for (auto it = state.begin(); it != state.end();) {
          if (!it->second.all_dead && it->second.bytes.empty()) {
            it = state.erase(it);
          } else {
            ++it;
          }
        }
        if (!state.empty()) {
          entry_states.try_emplace(&bb, std::move(state));
        }
      }
      visited_bbs.insert(&bb);
    }
  }
  return eliminated;
}

}  // namespace karyo::passes
