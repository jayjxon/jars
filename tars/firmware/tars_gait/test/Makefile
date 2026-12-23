# Host build of the FALL STOP test. No ESP32 toolchain needed:
# the sketch compiles against the Arduino/Wire/PCA9685 stubs here.
CXX ?= g++
CXXFLAGS ?= -std=c++17 -O1 -g -Wall -Wextra -Wno-unused-parameter -I.
# Arduino prepends Arduino.h to every sketch; do the same for the host build.
CXXFLAGS += -include Arduino.h

test_fall_stop: test_fall_stop.cpp ../tars_gait.ino Arduino.h Wire.h Adafruit_PWMServoDriver.h
	$(CXX) $(CXXFLAGS) -o $@ test_fall_stop.cpp

.PHONY: run clean
run: test_fall_stop
	./test_fall_stop

clean:
	rm -f test_fall_stop
