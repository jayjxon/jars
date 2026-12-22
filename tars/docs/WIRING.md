# TARS-mini wiring

## Block diagram

```
                     ┌──────────────────────────────┐
   camera / mic ────►│  Raspberry Pi Zero 2 W / Pi 5 │
                     │  • whisper/VAD/gate          │
                     │  • Gemini Live (cloud)       │
                     │  • face OLED                 │
                     └───────┬──────────────┬───────┘
                             │ UART         │ I2S
                             │ 115200       │
                     ┌───────▼────────┐   ┌─▼──────────────┐
                     │ ESP32-S3       │   │ MAX98357A amp  │──► 40 mm speaker
                     │ • gait loop    │   │ INMP441 mic ───│◄──
                     │ • IMU          │   └────────────────┘
                     │ • safety stop  │
                     └───────┬────────┘
                             │ I2C
                     ┌───────▼────────┐
                     │ PCA9685        │
                     └───────┬────────┘
                             │ PWM
              ┌──────────────┴──────────────┐
        swing L / swing R            lift L / lift R
          (MG996R)                     (MG996R)
```

## Pi 5 ↔ ESP32-S3 (UART)

| Pi 5 | ESP32-S3 | Notes |
|---|---|---|
| GPIO14 (TX) | GPIO44 (RX) | Cross over |
| GPIO15 (RX) | GPIO43 (TX) | Cross over |
| GND | GND | Always common |

Protocol: newline-terminated ASCII, see the header of
`firmware/tars_gait/tars_gait.ino` (`WALK`, `STOP`, `POSE <sl> <sr>`, ...).

## ESP32-S3 ↔ PCA9685 (I2C)

| ESP32-S3 | PCA9685 |
|---|---|
| GPIO8 | SDA |
| GPIO9 | SCL |
| 3V3 | VCC |
| GND | GND |
| - | V+ ← 6 V servo rail |

Servo channels: 0 = lift L, 1 = lift R, 2 = swing L, 3 = swing R,
4 = hip-roll L, 5 = hip-roll R.

## Power tree

```
3S LiPo (11.1 V, XT60)
  │
  ├─ main switch ── fuse (10 A)
  │     ├── 5V buck ──► Pi Zero 2 W / Pi 5 (USB-C, 5 V)
  │     ├── 6V/10A UBEC ─► PCA9685 V+ (servos)   + 1000 uF
  │     └── 5V/2A buck ──► ESP32-S3 (VIN)         + 100 uF
  │
  └─ balance lead ──► LiPo charger (never in-circuit while charging unattended)
```

Rules that matter:

- **Servo rail and logic rail are separate.** Servo stall current on the 5 V
  logic rail is how you get random resets mid-step.
- **Common ground everywhere**, including the Pi, ESP32 and servo rail.
- **Servo rail sizing:** six MG996R can stall ~15 A. Use a 10 A UBEC minimum
  with the 1000 uF cap, or a 15 A supply, and never share it with logic.
- **Bulk caps** at each rail: 1000 uF on servos, 100 uF on the MCU.
- **Fuse the main line.** A shorted LiPo is a fire, not a bug.
- Pi 5 wants 5 V/5 A (Zero 2 W: 5 V/2 A); do not power either from the servo
  UBEC.

## Audio

- I2S mic (INMP441): SCK, WS, SD to the Pi or ESP32; 3.3 V only.
- I2S amp (MAX98357A): DIN, BCLK, LRC to the same I2S bus; 5 V supply.
- Speaker in a sealed chamber, on a different panel from the mic.
- Software echo cancellation (WebRTC AEC / speexdsp) before the Gemini
  stream, or TARS will hear itself and try to join its own conversation.

## Power-saving hooks

- **Amp shutdown:** wire the MAX98357A `SD` pin to a Pi GPIO and drive it low
  when TARS is silent.
- **Wi-Fi power save:** `iw dev wlan0 set power_save on` when idle.
- **Face display:** blank or dim the screen between interactions
  (`vcgencmd display_power 0` for HDMI).
- **Pi 5 has no phone-like sleep.** For real standby, power-gate the Pi behind
  a MOSFET and let the ESP32 hold the wake word (~9 h -> ~100 h).
- The firmware already releases the swing servos after 5 s of stillness.

## Servo calibration
1. Power only the PCA9685, servos disconnected from the legs.
2. Run `POSE 0 0` and trim `SWING_NEUTRAL` until both legs are vertical.
3. Run `LIFT 0` and trim `LIFT_NEUTRAL` until both feet are level.
4. Reconnect the legs, then check `POSE -17 17` and `POSE 17 -17` for
   clearance before enabling `WALK`.
