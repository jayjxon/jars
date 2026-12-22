# TARS-mini BOM

Prices are rough 2026 USD estimates; check current listings. Links are
**Amazon search links, not ASINs** - product IDs rot, searches don't. I won't
invent a fake ASIN for a nicer-looking link.

## Tier 0 - Display model (~$5-15, assuming a printer)

| Part | Qty | Est. | Link | Notes |
|---|---|---|---|---|
| PETG or PLA filament | 100 g | ~$3 | [search](https://www.amazon.com/s?k=petg+filament+1.75mm) | Any decent brand |
| 6x3 mm magnets | 8 | ~$8 | [search](https://www.amazon.com/s?k=6x3mm+neodymium+magnets) | Optional, for snap joints |

Print: [Delphant print-in-place TARS](https://www.printables.com/model/225002-tars-interstellar-print-in-place).

## Tier 1 - Powered prop (~$60-100)

| Part | Qty | Est. | Link | Notes |
|---|---|---|---|---|
| ESP32-S3 DevKitC | 1 | $10 | [search](https://www.amazon.com/s?k=esp32-s3+devkitc) | Brain + Wi-Fi |
| SG90 / MG90S servos | 2-4 | $10-20 | [search](https://www.amazon.com/s?k=mg90s+servo) | Panel posing |
| PCA9685 servo driver | 1 | $7 | [search](https://www.amazon.com/s?k=pca9685+16+channel+servo+driver) | I2C PWM |
| 2S 18650 + BMS | 1 | $15 | [search](https://www.amazon.com/s?k=2s+18650+battery+bms) | Or a small 2S LiPo |
| 5V buck converter | 1 | $8 | [search](https://www.amazon.com/s?k=5v+3a+buck+converter) | Logic power |
| 0.96" OLED SSD1306 | 1 | $7 | [search](https://www.amazon.com/s?k=0.96+oled+i2c+ssd1306) | Face / status |

## Tier 2 - Walking + Gemini (the recommended build, ~$350-500)

### Compute and AI

| Part | Qty | Est. | Link | Notes |
|---|---|---|---|---|
| Raspberry Pi Zero 2 W | 1 | $15 | [search](https://www.amazon.com/s?k=raspberry+pi+zero+2+w) | **Default brain**: streams Gemini, runs wake word/VAD, drives the display at ~1 W |
| Raspberry Pi 5 8GB | 0-1 | $80 | [search](https://www.amazon.com/s?k=raspberry+pi+5+8gb) | Upgrade: local Whisper/gate models, heavy UI; +$65 and several watts |
| Raspberry Pi AI HAT+ 2 | 0-1 | $120-150 | [search](https://www.amazon.com/s?k=raspberry+pi+ai+hat+2) | Only with the Pi 5, only for local LLM/VLM. Not needed for the cloud/Gemini build |
| microSD 128GB | 1 | $15 | [search](https://www.amazon.com/s?k=sandisk+128gb+microsd) | Or NVMe via HAT |
| ESP32-S3 DevKitC | 1 | $10 | [search](https://www.amazon.com/s?k=esp32-s3+devkitc) | Real-time gait + servo bridge |

### Motion

| Part | Qty | Est. | Link | Notes |
|---|---|---|---|---|
| MG996R metal-gear servos | 4 | $16 | [search](https://www.amazon.com/s?k=mg996r+servo) | 2 swing, 2 lift; buy a 4-pack |
| PCA9685 servo driver | 1 | $7 | [search](https://www.amazon.com/s?k=pca9685+16+channel+servo+driver) | 16 channels is plenty |
| 608ZZ bearings | 4 | $8 | [search](https://www.amazon.com/s?k=608zz+bearing) | Main axle |
| M3 screws + heat-set inserts | 1 kit | $15 | [search](https://www.amazon.com/s?k=m3+heat+set+insert+kit) | The single most useful kit |
| Hip-roll servos (option A) | 2 | $16 | [search](https://www.amazon.com/s?k=mg996r+servo) | v2: side-stepping + balance |
| Servo U-brackets (option A) | 2 | $6 | [search](https://www.amazon.com/s?k=servo+u+bracket) | Hip mounts |
| Flanged bearings (option A) | 2 | $5 | [search](https://www.amazon.com/s?k=flanged+bearing+8mm) | Hip shaft support |
| Aluminum extrusion 2020 | 1 m | $12 | [search](https://www.amazon.com/s?k=2020+aluminum+extrusion) | Spine if you scale past 50 cm |

### Power

| Part | Qty | Est. | Link | Notes |
|---|---|---|---|---|
| 3S LiPo 11.1V 5000mAh XT60 | 1 | $45 | [search](https://www.amazon.com/s?k=3s+lipo+5000mah+xt60) | 55 Wh, ~2 h of walking |
| LiPo balance charger | 1 | $50 | [search](https://www.amazon.com/s?k=lipo+balance+charger) | Non-negotiable for safety |
| LiPo safe bag | 1 | $12 | [search](https://www.amazon.com/s?k=lipo+safe+bag) | Store and charge in it |
| 5V 5A buck (Pi 5) | 1 | $10 | [search](https://www.amazon.com/s?k=5v+5a+buck+converter) | USB-C out to the Pi |
| 6V 10A UBEC (servos) | 1 | $12 | [search](https://www.amazon.com/s?k=6v+10a+ubec) | Servo rail, isolated from logic |
| XT60 connectors + switch | 1 | $10 | [search](https://www.amazon.com/s?k=xt60+connectors) | Main power path |
| 1000uF cap | 2 | $5 | [search](https://www.amazon.com/s?k=1000uf+capacitor) | One per power rail, kills brownouts |

### Senses and voice

| Part | Qty | Est. | Link | Notes |
|---|---|---|---|---|
| INMP441 I2S mic | 1-2 | $8 | [search](https://www.amazon.com/s?k=inmp441+i2s+microphone) | Two + AEC for far-field |
| MAX98357A I2S amp | 1 | $7 | [search](https://www.amazon.com/s?k=max98357a) | 3W class D |
| 40 mm 4 ohm 3W speaker | 1 | $8 | [search](https://www.amazon.com/s?k=40mm+4+ohm+3w+speaker) | Sealed chamber |
| MPU6050 IMU | 1 | $6 | [search](https://www.amazon.com/s?k=mpu6050) | Balance feedback |

### Materials

| Part | Qty | Est. | Link | Notes |
|---|---|---|---|---|
| PETG filament | 1 kg | $20 | [search](https://www.amazon.com/s?k=petg+filament+1.75mm) | Structural parts |
| TPU filament | 250 g | $20 | [search](https://www.amazon.com/s?k=tpu+filament+95a) | Feet, flexors, gripper pads |

## Tools (buy once, ~$80)

| Part | Est. | Link |
|---|---|---|
| Pinecil soldering iron + tips | $35 | [search](https://www.amazon.com/s?k=pinecil+soldering+iron) |
| Digital multimeter | $25 | [search](https://www.amazon.com/s?k=digital+multimeter) |
| Silicone wire kit (22/18 AWG) | $12 | [search](https://www.amazon.com/s?k=silicone+wire+kit+22+awg) |
| Heat-shrink tubing | $8 | [search](https://www.amazon.com/s?k=heat+shrink+tubing+kit) |

## Totals

| Tier | Estimate |
|---|---|
| 0 - display | $5-15 |
| 1 - powered prop | $60-100 |
| 2 - walking + Gemini (Pi Zero 2 W, the default) | **~$300** (incl. LiPo + charger) |
| 2 with Pi 5 instead of Zero | +$65 |
| 2b - option A (hip roll) | +$25-30 |
| 2 + tools | +$80 |
| 3 - deluxe (Pi 5 + AI HAT, arms, screen, 2-mic array) | +$200-300 |

## Weight budget (40 cm build, ~1.5-1.9 kg)

| Subsystem | Estimate |
|---|---|
| Printed structure (PETG) | 450-600 g |
| 4x walk servos | 220 g |
| Option A (2 servos + mounts) | +150 g |
| 3S 5000 mAh LiPo | 400 g |
| Pi 5 + SD + fan (or Zero 2 W: 10 g) | 70 g |
| ESP32-S3 + PCA9685 + wiring | 60 g |
| Voice (amp, speaker, mics) | 50 g |
| Bearings, axle, screws | 120 g |

A 3S 3000 mAh pack saves ~150 g if the gait needs it.

## Not on Amazon

- **Rubik Pi 3** - Thundercomm / authorized distributors (~$179-299).
- **ReSpeaker mic arrays** - Seeed Studio.
- **Prusa/Bambu printers** - direct.

## Buy-first list (to start today)

ESP32-S3, MG996R 4-pack, PCA9685, M3 heat-set kit, 608 bearings,
1000uF caps. That's ~$60 and gets you a bench-testable leg.
