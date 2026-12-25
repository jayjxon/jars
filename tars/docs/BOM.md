# TARS-mini BOM

USD prices as listed on **Amazon, 2026-12-22** (before tax, they fluctuate).
ASIN links are real listings found that day; unverified items keep a search
link. Where Amazon has no sane listing, the note says where to buy instead.

## Tier 0 - Display model (~$5-15, assuming a printer)

| Part | Qty | Est. | Link | Notes |
|---|---|---|---|---|
| PETG or PLA filament | 100 g | ~$3 | [search](https://www.amazon.com/s?k=petg+filament+1.75mm) | Any decent brand |
| 6x3 mm magnets | 8 | ~$8 | [search](https://www.amazon.com/s?k=6x3mm+neodymium+magnets) | Optional snap joints |

Print: [Delphant print-in-place TARS](https://www.printables.com/model/225002-tars-interstellar-print-in-place).

## Tier 2 - Walking + Gemini (the default build)

### Compute and AI

| Part | Qty | Price | Verified listing | Notes |
|---|---|---|---|---|
| Raspberry Pi Zero 2 W | 1 | **$67.99** | [B09LH5SBPS](https://www.amazon.com/dp/B09LH5SBPS) | Amazon reseller markup! MSRP is $15 from Raspberry Pi/Micro Center. "W" = no header, "WH" = pre-soldered |
| Raspberry Pi 5 8GB (optional) | 0-1 | ~$80 | [search](https://www.amazon.com/s?k=raspberry+pi+5+8gb) | Upgrade: local AI models, heavy UI |
| microSD 128GB | 1 | ~$15 | [search](https://www.amazon.com/s?k=sandisk+128gb+microsd) | |
| ESP32-S3 DevKitC-1 N16R8 | 1 | $9.99 | [B0FPLVCTQD](https://www.amazon.com/dp/B0FPLVCTQD) | Octal PSRAM uses GPIO35-37 - keep them free of I2S |

### Motion

| Part | Qty | Price | Verified listing | Notes |
|---|---|---|---|---|
| MG996R metal-gear servo | 6 | $17.99/4-pack | [B0BYD9M1P3](https://www.amazon.com/dp/B0BYD9M1P3) | 55 g each. Real spec: **11 kg·cm @ 6 V (~1.08 Nm)**, stall 1.4-2.5 A |
| DS3218 servo (swing + hip roll) | 4 | ~$32 | [search](https://www.amazon.com/s?k=ds3218+servo) | **Required for the current trained policies**: 2.1 Nm on both swing and hip roll. MG996R's 1.08 Nm is short (getup falls to ~35%, walk artifacts) |
| PCA9685 16-ch driver | 1 | $6.59 | [B07RMTN4NZ](https://www.amazon.com/dp/B07RMTN4NZ) | Power servos from V+ terminal, not the Pi |
| 608ZZ bearings | 20 | $6.79 | [B07CVBSC9Y](https://www.amazon.com/dp/B07CVBSC9Y) | 2RS is better for dusty feet |
| M3 screws + heat-set kit | 1 | $13.98 | [B0G8JLX1HR](https://www.amazon.com/dp/B0G8JLX1HR) | Add [ruthex inserts B08BCRZZS3](https://www.amazon.com/dp/B08BCRZZS3) if not included |
| Servo U-bracket (hip) | 2 sets | $13.99 | [B07PQ12TXS](https://www.amazon.com/dp/B07PQ12TXS) | Verify hole spacing fits MG996R, not MG90S |
| Flanged bearing F608ZZ | 10 | $9.99 | [B0CZNCYRZP](https://www.amazon.com/dp/B0CZNCYRZP) | Hip shaft support |

### Power

| Part | Qty | Price | Verified listing | Notes |
|---|---|---|---|---|
| 3S LiPo 5200 mAh 50C XT60 | 1 | $34.99 | [B0972RKJDS](https://www.amazon.com/dp/B0972RKJDS) | **343 g**, 132x43x25 mm. Check it fits |
| LiPo balance charger (B6AC class) | 1 | ~$37.99 | [search](https://www.amazon.com/s?k=b6ac+lipo+charger) | ASIN not captured. ISDT K4 is $239, overkill |
| LiPo safe bag | 1 | $14.99 | [B07KZQZBN2](https://www.amazon.com/dp/B07KZQZBN2) | Charge in it, never unattended |
| 5 V buck (Mini560 10-pack) | 1 | $9.99 | [B0CWL8YMRZ](https://www.amazon.com/dp/B0CWL8YMRZ) | Fine for a Zero; a Pi 5 wants a PD supply |
| 6 V UBEC (servo rail) | 1 | $19.99 | [B071CHGWRM](https://www.amazon.com/dp/B071CHGWRM) | **6 A continuous / 10 A peak** - six MG996R can pull 8-15 A, stagger moves |
| 30-40 mm 5 V fan | 1 | ~$4 | [search](https://www.amazon.com/s?k=30mm+5v+fan) | Thermal audit: UBEC hotspot is 60-100 K above ambient sealed; chimney vents alone remove only 1-2 W, the fan removes >10 W |
| XT60 connectors | 12 pairs | $6.99 | [B0DPBP1N59](https://www.amazon.com/dp/B0DPBP1N59) | Amass, not clones; add a switch separately |
| 1000 uF cap | 10 | $5.49 | [B0B63CCQ2N](https://www.amazon.com/dp/B0B63CCQ2N) | Low-ESR better: [B0F8C1VMT6](https://www.amazon.com/dp/B0F8C1VMT6) |

### Senses and voice

| Part | Qty | Price | Verified listing | Notes |
|---|---|---|---|---|
| INMP441 I2S mic | 3 | $9.99 | [B0H1D77BN8](https://www.amazon.com/dp/B0H1D77BN8) | Two + AEC for far-field |
| MAX98357A I2S amp | 2 | $7.78 | [B0DPJRLMDJ](https://www.amazon.com/dp/B0DPJRLMDJ) | Gain set by the SD-pin resistor |
| 40 mm 4 ohm 3 W speaker | 2 | $9.28 | [B01LN8ONG4](https://www.amazon.com/dp/B01LN8ONG4) | Needs a sealed chamber |
| MPU6050 GY-521 | 1 | $6.99 | [B01DK83ZYQ](https://www.amazon.com/dp/B01DK83ZYQ) | **End-of-life and heavily cloned** - verify WHO_AM_I=0x68; 3.3 V logic. MPU6500/ICM-20948 are safer |
| AS5600 magnetic encoder | 6 | $9.99/5-pack | [search](https://www.amazon.com/s?k=as5600+magnetic+encoder) | 12-bit absolute joint feedback - the cheap encoder option |
| TCA9548A I2C mux | 1 | $5.99/2 | [search](https://www.amazon.com/s?k=tca9548a+i2c+multiplexer) | All AS5600s share address 0x36 |
| INA226 current sensor | 1 | $9.88/2 | [search](https://www.amazon.com/s?k=ina226+current+sensor) | Servo-rail load / stall detection |
| Downward height rangefinder (VL53L0X or analog Sharp class) | 1 | ~$4 | [search](https://www.amazon.com/s?k=vl53l0x+distance+sensor) | **Required for getup policy** (`--height-sensor` / `TARS_HEIGHT_SENSOR=1`); measures torso height error (sim models 2 mm noise). Calibrate slope/offset in firmware |
| FSR foot switch | 2 | $6.99 | [search](https://www.amazon.com/s?k=fsr+402+force+sensor) | Contact feedback for the gait |
| 0.96" OLED SSD1306 | 3 | $9.99 | [B0D2RMQQHR](https://www.amazon.com/dp/B0D2RMQQHR) | 0x3C or 0x3D, 128x64 or 128x32 - check before printing the mount |

### Materials

| Part | Qty | Price | Verified listing | Notes |
|---|---|---|---|---|
| PETG filament 1 kg | 1 | $18.99 | [B0HMRN8NV1](https://www.amazon.com/dp/B0HMRN8NV1) | |
| TPU 95A 250 g | 1 | $8.99 | [B0FMRJN1MN](https://www.amazon.com/dp/B0FMRJN1MN) | Feet, flexors, pads. TPU 85A walks better on hard/smooth floors (75% vs 60% avg survival in sim) if you can get it |
| Anti-slip rubber pad | 1 sheet | ~$2 | [search](https://www.amazon.com/s?k=anti-slip+rubber+pad+sheet) | Best sim foot material (85% avg survival): glue 2-3 mm onto a PETG foot core |

## Tools (buy once)

| Part | Est. | Link |
|---|---|---|
| Pinecil soldering iron | $39.99 | [B096X6SG13](https://www.amazon.com/dp/B096X6SG13) - needs a 65 W+ PD supply and tips |
| Multimeter | $10-35 | [B0B57L9FNL](https://www.amazon.com/dp/B0B57L9FNL) (Klein MM325) or a $10 basic one |
| Silicone wire kit (22/18 AWG) | $12 | [search](https://www.amazon.com/s?k=silicone+wire+kit+22+awg) |
| Heat-shrink tubing | $8 | [search](https://www.amazon.com/s?k=heat+shrink+tubing+kit) |

## Totals

| Tier | Estimate |
|---|---|
| 0 - display | $5-15 |
| 1 - powered prop | $60-100 |
| **2 - walking + Gemini (as listed above)** | **~$360** |
| 2 if the Pi Zero 2 W is bought at MSRP | ~$310 |
| 2 with Pi 5 instead of Zero | +$65 |
| 2 + tools | +$90-120 |

## Weight budget (40 cm build, ~1.5-1.9 kg)

| Subsystem | Estimate |
|---|---|
| Printed structure (PETG) | 450-600 g |
| 4x DS3218 + 2x MG996R servos | ~360 g |
| 3S 5200 mAh LiPo | 343 g (verified) |
| Pi Zero 2 W (or Pi 5: 70 g) | 10 g |
| ESP32-S3 + PCA9685 + wiring | 60 g |
| Voice (amp, speaker, mics) | 50 g |
| Bearings, axle, screws, UBEC | 150 g |

## Corrections and risks (verified 2026-12-22)

- **Pi Zero 2 W on Amazon costs 4.5x MSRP.** Buy at $15 when in stock.
- **MG996R torque is often overstated by sellers.** TowerPro spec: 11 kg·cm @ 6 V, not the 13-15 kg·cm seen on marketplace listings. The current full-realism policies require 2 Nm on **both swing and hip roll** (4x DS3218); stock MG996R at ~1.08 Nm fails getup (~35% standing) and walking. Either buy 4 DS3218 or retrain explicitly at 1.08 Nm with much lower expectations.
- **Servo current is the power budget's weak point:** 6 servos × 1.4-2.5 A stall. The 6 A-continuous UBEC is marginal; stagger moves and keep the 1000 uF on the rail.
- **MPU6050 is EOL and frequently faked.** Verify WHO_AM_I; consider MPU6500 or ICM-20948.
- **Cheap encoder stack (~$20-25, +20 g):** 6x AS5600 + TCA9548A mux on the existing I2C bus gives 12-bit absolute joint feedback (backlash and compliance measurement); an INA226 on the servo rail gives stall detection. Far cheaper than ST3215 bus servos (~$100-130).
- **ESP32-S3 N16R8:** octal PSRAM occupies GPIO35-37 - don't use those pins for I2S.
- **Pi 5 + plain buck:** no USB-C PD negotiation means 5 V/3 A. A Zero 2 W is happy on any 5 V/2.5 A source.
- **608ZZ is metal-shielded;** 608-2RS survives dust better.
- **Pinecil's $40 does not include** the PD supply or tips.
