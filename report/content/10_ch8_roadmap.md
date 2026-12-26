# CHAPTER 8: ROADMAP FOR FUTURE IMPROVEMENTS

All items below represent **planned future work** beyond the current verified repository:

1. **IoT Soil-Moisture and Weather Telemetry via LoRa/MQTT (Future Work):** Connect physical capacitive soil-moisture probes, DHT22 ambient temperature/humidity sensors, and tipping-bucket rain gauges built in **ECE** embedded labs to a lightweight MQTT/LoRaWAN broker feeding real-time observations directly into `IrrigationEnv` and `crop_recommender.py`.
2. **Edge Deployment and Quantization on Raspberry Pi / NVIDIA Jetson (Future Work):** Export `disease_cnn.pt` and `ppo_irrigation.zip` to ONNX or TorchScript with INT8 post-training quantization so leaf diagnosis and irrigation control execute locally on solar-powered field gateways without cloud dependence.
3. **Full-Scale Real PlantVillage and Local Field Dataset Training (Future Work):** Train `MobileNetV2` and `EfficientNet-B0` on the complete 38-class Kaggle PlantVillage corpus (`python -m src.dl.download_plantvillage`) supplemented by regional Indian crop images captured under natural outdoor lighting and occlusion, alongside pre-inference blur filtering.
4. **UAV / Drone Multispectral Canopy Imaging (Future Work):** Extend the visual perception pipeline from single-leaf close-ups to ortho-mosaicked drone RGB/NDVI strips for plot-scale early blight and nutrient stress mapping.
5. **Multilingual Voice Interface in Hindi and Regional Languages (Future Work):** Integrate speech-to-text (Whisper) and text-to-speech pipelines ahead of the LangGraph router so farmers can interact with AgriMind verbally in Hindi and regional dialects.
6. **Agronomic Field Validation Trials (Future Work):** Partner with agricultural extension plots to validate RL irrigation water savings and crop recommendations against real seasonal yield measurements and soil lab assays.
7. **Continuous MLOps and Data-Drift Monitoring (Future Work):** Track distribution shifts in incoming soil NPK measurements, confidence calibration, and query intents using structured telemetry logs and scheduled retraining triggers.
8. **Privacy-Preserving Federated Learning Across Farms (Future Work):** Enable distributed regional farms to collaboratively refine disease classification weights without uploading raw private farm imagery to a central server.

