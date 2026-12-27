// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: all lines of an input and an output array along one axis. Which of them
// are transformed together, by which thread, and whether in lock step or one by one.

// ---- groups of lines, and the share of a thread ----

// All lines of two arrays along one axis, cut into groups. The lines along the innermost of the
// other axes, a run, have a constant distance from each other; a group is a part of a run.
//
// How a group is transformed should not depend on the number of threads, or the last bits of the
// result would. So the groups are the same for all threads, and a thread that has only a part of
// one knows how large the whole is.
//
// If there are several threads, each of them takes its share first. Then next() goes from group to
// group.
class line_partition
  {
  public:
  struct group
    {
    ptrdiff_t in_offset, out_offset;  // of its first line, in bytes
    size_t count;                     // lines of it that this thread has
    size_t whole;                     // all its lines
    };

  private:
  struct axis
    {
    size_t length;
    ptrdiff_t in_stride, out_stride;  // bytes
    size_t position;                  // of the current group
    };
  std::vector<axis> axes;  // all axes but the one of the transform, the innermost one last
  size_t remaining;        // lines of this thread, from the current group on
  bool own_groups;         // this thread cuts groups from its share only, see share_evenly()
  group current;

  static size_t magnitude(ptrdiff_t stride) { return size_t(stride < 0 ? -stride : stride); }
  // whether neighbours along axis a are closer to each other than along b; the output counts first
  static bool closer(const axis &a, const axis &b)
    {
    const size_t out_a = magnitude(a.out_stride), out_b = magnitude(b.out_stride);
    return out_a != out_b ? out_a < out_b : magnitude(a.in_stride) < magnitude(b.in_stride);
    }
  // An insertion sort: there are few axes, and those with equal strides have to keep their order.
  void sort_axes()
    {
    for (size_t k = 1; k < axes.size(); ++k)
      for (size_t j = k; (j > 0) && closer(axes[j - 1], axes[j]); --j)
        std::swap(axes[j - 1], axes[j]);
    }
  // makes one axis of two where the lines go on at the same distance
  void merge_axes()
    {
    for (size_t k = axes.size(); k-- > 1;)
      {
      const axis outer = axes[k - 1], inner = axes[k];
      const ptrdiff_t length = ptrdiff_t(inner.length);
      if ((outer.in_stride == length * inner.in_stride) &&
          (outer.out_stride == length * inner.out_stride))
        {
        axes[k - 1] = {outer.length * inner.length, inner.in_stride, inner.out_stride, 0};
        axes.erase(axes.begin() + ptrdiff_t(k));
        }
      }
    }
  // moves the current position along an axis
  void move(axis &a, ptrdiff_t steps)
    {
    a.position += size_t(steps);
    current.in_offset += steps * a.in_stride;
    current.out_offset += steps * a.out_stride;
    }

  public:
  // transformed_axis: the one along the lines
  line_partition(const shape_t &shape, const stride_t &in_strides, const stride_t &out_strides,
      size_t transformed_axis)
      : remaining(1), own_groups(false), current{0, 0, 0, 0}
    {
    axes.reserve(shape.size());
    for (size_t a = 0; a < shape.size(); ++a)
      if ((a != transformed_axis) && (shape[a] > 1))
        {
        axes.push_back({shape[a], in_strides[a], out_strides[a], 0});
        remaining *= shape[a];
        }
    sort_axes();
    merge_axes();
    if (axes.empty()) axes.push_back({1, 0, 0, 0});
    }

  // distance between the lines of a group, in bytes
  ptrdiff_t in_line_stride() const { return axes.back().in_stride; }
  ptrdiff_t out_line_stride() const { return axes.back().out_stride; }
  size_t run_length() const { return axes.back().length; }
  const group &current_group() const { return current; }

  // Takes this thread's share of the lines, in units of so many lines of a run or what is left at
  // its end. False, and nothing is done, if there are fewer units than threads.
  bool share(size_t unit)
    {
    const size_t threads = threading::num_threads(), thread = threading::thread_id();
    const size_t run = run_length(), units_per_run = (run + unit - 1) / unit;
    const size_t units = remaining / run * units_per_run;
    if ((units < threads) && (unit > 1)) return false;
    const auto lines_in = [=](size_t first_units)
    { return first_units / units_per_run * run + first_units % units_per_run * unit; };
    size_t first = lines_in(units * thread / threads);
    remaining = lines_in(units * (thread + 1) / threads) - first;
    for (size_t k = axes.size(); k-- > 0;)
      {
      move(axes[k], ptrdiff_t(first % axes[k].length));
      first /= axes[k].length;
      }
    return true;
    }
  // The largest number of lines that a thread would get from share_evenly()
  size_t lines_per_thread() const
    {
    const size_t threads = threading::num_threads();
    return (remaining + threads - 1) / threads;
    }
  // Shares the lines evenly. Each thread cuts groups of its own from them.
  void share_evenly()
    {
    own_groups = true;
    share(1);
    }

  // Moves on to the next group, which has at most `limit` lines. False: there is none.
  bool next(size_t limit)
    {
    if (current.count == remaining) return false;
    remaining -= current.count;
    move(axes.back(), ptrdiff_t(current.count));
    for (size_t k = axes.size() - 1; axes[k].position == axes[k].length; --k)
      {
      move(axes[k], -ptrdiff_t(axes[k].length));
      move(axes[k - 1], 1);
      }
    const size_t position = axes.back().position, left_in_run = run_length() - position;
    if (own_groups)
      {
      current.count = std::min(remaining, std::min(limit, left_in_run));
      current.whole = run_length();  // so that all threads choose the same way
      }
    else
      {
      const size_t before = position % limit;  // lines of the group that another thread has
      current.whole = std::min(limit, left_in_run + before);
      current.count = std::min(remaining, current.whole - before);
      }
    return true;
    }
  };

// The number of lines in a group whose transform in lock step needs so many rows of complex numbers
// in scratch memory. Lines that lie side by side fill whole cache lines, and so much of a row that
// a page or a cache line is visited only once. For other lines, the result is 0 if there is not
// enough room for one vector of them.
template<typename T0>
size_t group_size(size_t scratch_rows, bool side_by_side)
  {
  const size_t lanes = lanes_per_register<T0>(), complex_bytes = 2 * sizeof(T0);
  const size_t widest = side_by_side && (scratch_rows > tuning::max_rows_of_narrow_group())
      ? POCKETFFT_RVV_GROUP_BYTES
      : tuning::narrow_bytes();
  const size_t room = side_by_side
      ? std::max(tuning::cache_line_bytes(), tuning::max_group_bytes_columns() / scratch_rows)
      : tuning::max_group_bytes_lines() / scratch_rows;
  const size_t lines = std::min(widest, room) / complex_bytes / lanes * lanes;
  if (lines > 0) return lines;
  return side_by_side || (room >= lanes * complex_bytes) ? lanes : 0;
  }

// ---- in lock step or one by one ----

// What the choice depends on, apart from the arrays
struct lock_step_conditions
  {
  size_t scratch_rows;    // rows of complex numbers that lock step needs in scratch memory
  size_t min_lines;       // groups with fewer lines are transformed one by one
  size_t min_transposed;  // the same for lines that do not lie side by side; 0: always one by one
  bool slow_lines;        // scalar code has a part in the transform of a single line
  };

// Lines that are transformed together
template<typename In, typename Out>
struct line_group
  {
  array_lines<const In> in;
  array_lines<Out> out;
  size_t count;    // lines
  size_t largest;  // lines of the largest group: scratch memory for so many is enough for all
  bool lock_step;  // whether it pays to transform them in lock step
  };

// So many neighbouring lines share a cache line in the array with the smaller elements.
template<typename In, typename Out>
constexpr size_t lines_per_cache_line()
  {
  return tuning::cache_line_bytes() / (sizeof(In) < sizeof(Out) ? sizeof(In) : sizeof(Out));
  }

// This thread's share of the lines of two arrays, group by group
template<typename In, typename Out>
class line_groups
  {
  private:
  using T0 = typename number_of<Out>::type;
  line_partition partition;
  lock_step_conditions conditions;
  const char *const in_data;
  char *const out_data;
  line_group<In, Out> group;  // the current one
  bool side_by_side;          // the lines, in both arrays
  bool few_lines = false;     // at most half a vector for each thread

  // Whether so many lines fill the vectors well enough for lock step. Lines side by side are ready
  // for it. Others must be transposed on both sides; the longer they are, the better they fill the
  // vectors by themselves.
  bool lock_step_pays(size_t lines) const
    {
    if (few_lines) return false;
    const size_t lanes = lanes_per_register<T0>();
    if (side_by_side) return tuning::fill_half(lines, lanes);
    if ((conditions.min_transposed == 0) || (lines < conditions.min_transposed)) return false;
    const size_t longest = tuning::registers_of_a_long_line() * lanes;
    return conditions.slow_lines || (std::max(group.in.length, group.out.length) <= longest) ||
        tuning::fill_three_quarters(lines, (lines + lanes - 1) / lanes * lanes);
    }

  // The threads share whole vectors of lines, if there are enough. Otherwise all of them get lines
  // nevertheless: more than half a vector is transformed in lock step, fewer lines one by one.
  void share_lines()
    {
    const size_t lanes = lanes_per_register<T0>();
    if (partition.share(all_in_lock_step() ? lanes : 1)) return;
    if (side_by_side && tuning::fill_half(partition.lines_per_thread(), lanes))
      partition.share_evenly();
    else
      {
      few_lines = true;
      partition.share(1);
      }
    }

  public:
  line_groups(
      const cndarr<In> &in, ndarr<Out> &out, size_t axis, const lock_step_conditions &wanted)
      : partition(in.shape(), in.stride(), out.stride(), axis),
        conditions(wanted),
        in_data(in.data()),
        out_data(out.data())
    {
    group.in = {in_data, in.stride(axis), partition.in_line_stride(), in.shape(axis)};
    group.out = {out_data, out.stride(axis), partition.out_line_stride(), out.shape(axis)};
    side_by_side = group.in.side_by_side() && group.out.side_by_side();
    const size_t lanes = lanes_per_register<T0>();
    const size_t lines = group_size<T0>(conditions.scratch_rows, side_by_side);
    if (lines < lanes)
      conditions.min_transposed = 0;
    else if (conditions.min_transposed != 0)
      conditions.min_transposed = std::max(conditions.min_transposed, lanes);
    group.largest = std::max(lines, lines_per_cache_line<In, Out>());  // see one_by_one()
    if (threading::num_threads() > 1) share_lines();
    }

  // whether lock step is the way for the arrays as a whole, if all their numbers are aligned
  bool all_in_lock_step() const
    {
    return lock_step_pays(std::min(group.largest, partition.run_length()));
    }

  // the next group, or null if none is left
  const line_group<In, Out> *next()
    {
    if (!partition.next(group.largest)) return nullptr;
    const line_partition::group &lines = partition.current_group();
    group.in.first = in_data + lines.in_offset;
    group.out.first = out_data + lines.out_offset;
    group.count = lines.count;
    group.lock_step = (lines.whole >= conditions.min_lines) && lock_step_pays(lines.whole) &&
        group.in.aligned() && group.out.aligned();
    return &group;
    }
  };

// ---- all lines of two arrays ----

// Copies of lines that are not consecutive, for one_by_one()
template<typename T0>
struct line_buffers
  {
  line_buffer<T0> in, out;
  };

// Transforms the lines of a group with line(from, to, scratch), where both are consecutive. Lines
// that are not go through buffers, so many at a time that neighbours share the cache lines they
// come from or go to.
template<typename In, typename Out, typename T0, typename Line>
void one_by_one(
    const line_group<In, Out> &group, line_buffers<T0> &buffers, T0 *scratch, const Line &line)
  {
  const array_lines<const In> &in = group.in;
  const array_lines<Out> &out = group.out;
  const bool copy_in = !in.consecutive(), copy_out = !out.consecutive();
  const bool neighbours = in.side_by_side() || out.side_by_side();
  const size_t at_once = neighbours ? lines_per_cache_line<In, Out>() : 1;
  if (copy_in) buffers.in.reserve(at_once, in.length * in.numbers);
  if (copy_out) buffers.out.reserve(at_once, out.length * out.numbers);
  for (size_t begin = 0, count; begin < group.count; begin += count)
    {
    count = std::min(at_once, group.count - begin);
    if (copy_in) in.gather(buffers.in, begin, count);
    for (size_t k = 0; k < count; ++k)
      line(copy_in ? buffers.in.line(k) : in.line_address(begin + k),
          copy_out ? buffers.out.line(k) : out.line_address(begin + k), scratch);
    if (copy_out) out.scatter(buffers.out, begin, count);
    }
  }

// Transforms this thread's share of the lines of two arrays.
//   rows(group)               does a group in lock step; false, and nothing is done, if the length
//                             is not suited for that
//   line(from, to, scratch)   does one line, between consecutive elements, with scratch_size
//   numbers
//                             of scratch memory
template<typename In, typename Out, typename T0, typename Rows, typename Line>
void transform_lines(line_groups<In, Out> &groups, scratch_memory<T0> &memory, size_t scratch_size,
    const Rows &rows, const Line &line)
  {
  line_buffers<T0> buffers;
  while (const line_group<In, Out> *group = groups.next())
    if (!group->lock_step || !rows(*group))
      one_by_one(*group, buffers, memory.get(scratch_size), line);
  }
