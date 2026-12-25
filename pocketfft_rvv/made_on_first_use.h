// SPDX-License-Identifier: BSD-3-Clause
// Copyright (C) 2026 the pocketfft-rvv authors
//
// Part of pocketfft_rvv.h: an object that is made by the first thread that needs it.

// Plans have parts that most programs never use, and several threads may use a plan at once. If two
// of them make the object at the same time, both take the one that was ready first.
template<typename Object>
class made_on_first_use
  {
  private:
  mutable std::atomic<Object *> object;

  template<typename Make>
  POCKETFFT_NOINLINE const Object &make_now(const Make &make) const
    {
    std::unique_ptr<Object> made(make());
    Object *other = nullptr;
    if (!object.compare_exchange_strong(other, made.get(), std::memory_order_acq_rel))
      return *other;  // that of a faster thread
    return *made.release();
    }

  public:
  made_on_first_use() : object(nullptr) {}
  made_on_first_use(made_on_first_use &&other) noexcept : object(other.object.exchange(nullptr)) {}
  made_on_first_use &operator=(made_on_first_use &&other) noexcept
    {
    delete object.exchange(other.object.exchange(nullptr));
    return *this;
    }
  // No other thread may use the object any more, so this needs no fence.
  ~made_on_first_use() { delete object.load(std::memory_order_relaxed); }

  // Takes a new object in the constructor of a plan, before other threads know the plan.
  const Object &set(Object *made)
    {
    object.store(made, std::memory_order_relaxed);
    return *made;
    }
  // The object, or null if nobody has needed it yet
  const Object *if_made() const { return object.load(std::memory_order_acquire); }
  // The object. If there is none yet, make() returns a pointer to a new one.
  template<typename Make>
  const Object &get(const Make &make) const
    {
    const Object *const present = if_made();
    return present != nullptr ? *present : make_now(make);
    }
  };
