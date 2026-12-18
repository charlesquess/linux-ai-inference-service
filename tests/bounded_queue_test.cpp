#include "bounded_queue.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <iostream>
#include <thread>

int main() {
  using demo::BoundedQueue;
  using namespace std::chrono_literals;

  {
    BoundedQueue<int> q(2);
    assert(q.try_push(1));
    assert(q.try_push(2));
    assert(!q.try_push(3)); // full
    int v = 0;
    assert(q.pop(v) && v == 1);
    assert(q.try_push(3));
    assert(q.pop(v) && v == 2);
    assert(q.pop(v) && v == 3);
    q.close();
    assert(!q.pop(v));
  }

  {
    BoundedQueue<int> q(1);
    assert(q.push(7));
    std::thread producer([&] { assert(!q.push(8)); });
    q.close();
    producer.join();
    int v;
    assert(q.pop(v) && v == 7);
    assert(!q.pop(v));
  }
  {
    BoundedQueue<int> q(1);
    std::atomic<bool> woke{false};
    std::thread consumer([&] {
      int v = 0;
      bool ok = q.pop(v);
      woke = !ok;
    });
    std::this_thread::sleep_for(20ms);
    q.close();
    consumer.join();
    assert(woke.load());
  }

  std::cout << "bounded_queue tests passed\n";
  return 0;
}
