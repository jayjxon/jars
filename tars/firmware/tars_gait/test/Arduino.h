// Minimal Arduino core stub so tars_gait.ino compiles and runs on the host.
// Only the pieces the sketch uses are implemented; time is a fake clock the
// test advances by hand, and Serial keeps its output in a string.
#pragma once

#include <cmath>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>

constexpr float PI = 3.14159265358979f;
constexpr float DEG_TO_RAD = PI / 180.0f;
constexpr float RAD_TO_DEG = 180.0f / PI;

inline int constrain(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float constrain(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline float min(float a, float b) { return a < b ? a : b; }
inline float max(float a, float b) { return a > b ? a : b; }

// Fake clock: the test advances it between ticks.
inline unsigned long g_millis = 0;
inline unsigned long g_micros = 0;
inline unsigned long millis() { return g_millis; }
inline unsigned long micros() { return g_micros; }

class String {
 public:
  String() {}
  String(const char *s) : s_(s) {}
  explicit String(const std::string &s) : s_(s) {}

  void trim() {
    size_t b = s_.find_first_not_of(" \t\r\n");
    size_t e = s_.find_last_not_of(" \t\r\n");
    s_ = (b == std::string::npos) ? "" : s_.substr(b, e - b + 1);
  }
  unsigned int length() const { return (unsigned int)s_.size(); }
  bool startsWith(const char *p) const { return s_.rfind(p, 0) == 0; }
  bool equalsIgnoreCase(const char *p) const {
    std::string o(p);
    if (o.size() != s_.size()) return false;
    for (size_t i = 0; i < s_.size(); i++) {
      if (tolower((unsigned char)s_[i]) != tolower((unsigned char)o[i])) return false;
    }
    return true;
  }
  String substring(unsigned int from) const { return String(s_.substr(from)); }
  String substring(unsigned int from, unsigned int to) const {
    return String(s_.substr(from, to - from));
  }
  float toFloat() const { return strtof(s_.c_str(), nullptr); }
  const char *c_str() const { return s_.c_str(); }

  String &operator+=(char c) { s_ += c; return *this; }
  String &operator+=(const char *p) { s_ += p; return *this; }
  bool operator==(const char *p) const { return s_ == p; }
  bool operator==(const String &o) const { return s_ == o.s_; }

 private:
  std::string s_;
};

class SerialClass {
 public:
  std::string out;          // everything the sketch printed
  std::deque<char> in;      // bytes waiting for Serial.read()

  void begin(unsigned long) {}
  int available() { return (int)in.size(); }
  int read() {
    if (in.empty()) return -1;
    char c = in.front();
    in.pop_front();
    return c;
  }
  void feed(const std::string &s) {
    for (char c : s) in.push_back(c);
  }

  void print(const char *s) { out += s; }
  void print(char c) { out += c; }
  void print(int v) { out += std::to_string(v); }
  void print(unsigned v) { out += std::to_string(v); }
  void print(long v) { out += std::to_string(v); }
  void print(float v) { out += std::to_string(v); }
  void print(float v, int digits) {
    char b[48];
    snprintf(b, sizeof b, "%.*f", digits, (double)v);
    out += b;
  }
  void print(double v, int digits) {
    char b[48];
    snprintf(b, sizeof b, "%.*f", digits, v);
    out += b;
  }
  void println() { out += '\n'; }
  void println(const char *s) { print(s); out += '\n'; }
  void println(int v) { print(v); out += '\n'; }
  void println(float v) { print(v); out += '\n'; }
  void println(float v, int digits) { print(v, digits); out += '\n'; }
};

inline SerialClass Serial;
