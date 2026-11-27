#pragma once

#include <functional>
#include <unordered_map>

namespace absl {

template <typename K, typename V, typename Hash = std::hash<K>, typename Eq = std::equal_to<K>>
using flat_hash_map = std::unordered_map<K, V, Hash, Eq>;

}  // namespace absl
