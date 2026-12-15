# The SynapSense watch

## Real device

| On the wrist | Off the wrist | Back (skin side) |
|---|---|---|
| ![On the wrist](photo_on_wrist_green.jpg) | ![LED blue](photo_led_blue.jpg) | ![HR sensor](photo_back_hr_sensor.jpg) |
| Worn on the wrist. The RGB LED blinks **green**: the watch detects skin contact and is monitoring. | Lying on the table. The LED blinks **blue**: not worn, so no seizure alerts are raised. The small hole is the reset pin hole. | Skin side. The MAX30102 sensor sits flush in the open floor window (its red LED is on) and is used for the wear check. The USB-C slot at the end is for charging and flashing. |

3D-printed case (36.0 x 25.5 x 20.6 mm) on a 22 mm quick-release nylon strap.

## Inside the watch (drawings, to scale)

![Exploded view](watch_exploded.png)

Exploded view. From top to bottom: lid with LED window and reset hole, Seeed XIAO nRF52840 Sense
(6-axis IMU at 26 Hz, on-device Random Forest model, BLE alerts to the phone), 3.7 V 200 mAh LiPo
(502020 with protection circuit), MAX30102 pulse sensor facing down, and the printed case.

![Cross-section](watch_section.png)

Cross-section on the wrist. The sensor touches the skin through the floor window, the sensor wires run
through the wire bay at the back, and the battery leads go to the BAT+/BAT- pads under the XIAO.

SVG versions: [watch_exploded.svg](watch_exploded.svg), [watch_section.svg](watch_section.svg).
