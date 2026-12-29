#pragma once

#include <variant>
#include <vector>

namespace qpcu {

// x <- P_S P_M x
struct ER {
  int n;
};

// x <- P_M x inside the support, x - beta P_M x outside.
struct HIO {
  int n;
  float beta = 0.9f;
};

// x <- (beta / 2)(R_S R_M x + x) + (1 - beta) P_M x
struct RAAR {
  int n;
  float beta = 0.9f;
};

enum class Threshold { max, rms };

// Re-derives the support from the Gaussian-blurred object magnitude. The
// threshold is relative to the blurred maximum (`max`) or to the rms inside the
// current support (`rms`); the two scales do not transfer.
struct Shrinkwrap {
  float threshold = 0.3f;
  float sigma = 1.0f;
  Threshold method = Threshold::max;
};

// How detwin cuts the support: below its centre of mass along one axis
// (half_support), or to the first half of the array along the first two axes
// (quadrant_support).
enum class Cut { half, quadrant };

// Cuts the support until the matching DetwinEnd, which restores the support
// saved here. `axis` applies to Cut::half only.
struct DetwinBegin {
  int axis = 0;
  Cut cut = Cut::half;
};

struct DetwinEnd {};

// Multiplies the measured amplitude by a Gaussian centred on q = 0 until the
// matching WindowEnd. Its standard deviation along each axis is `width` times the
// extent. The errors in between are relative to the windowed amplitude.
struct WindowBegin {
  float width;
};

struct WindowEnd {};

using Op = std::variant<ER, HIO, RAAR, Shrinkwrap, DetwinBegin, DetwinEnd, WindowBegin, WindowEnd>;

// A flat list of operations. repeat() and detwin() expand in place, so a backend
// only ever walks a vector and never recurses.
struct Recipe {
  std::vector<Op> ops;

  // Number of iterations that each produce one error value.
  int iterations() const;
};

namespace detail {
inline void append(Recipe& r, const Recipe& part) {
  r.ops.insert(r.ops.end(), part.ops.begin(), part.ops.end());
}
inline void append(Recipe& r, const Op& op) { r.ops.push_back(op); }
}  // namespace detail

template <class... Parts>
Recipe recipe(const Parts&... parts) {
  Recipe r;
  (detail::append(r, parts), ...);
  return r;
}

template <class... Parts>
Recipe repeat(int n, const Parts&... parts) {
  const Recipe body = recipe(parts...);
  Recipe r;
  for (int i = 0; i < n; ++i) detail::append(r, body);
  return r;
}

template <class... Parts>
Recipe detwin(const Parts&... parts) {
  return recipe(DetwinBegin{}, parts..., DetwinEnd{});
}

template <class... Parts>
Recipe window(float width, const Parts&... parts) {
  return recipe(WindowBegin{width}, parts..., WindowEnd{});
}

// RAAR, a detwin pass, then shrinkwrapped RAAR and ER: QoraPhase's default.
Recipe default_recipe();

// Throws std::invalid_argument on non-positive counts or widths, and on
// unbalanced or nested detwin or window.
void validate(const Recipe& recipe);

}  // namespace qpcu
