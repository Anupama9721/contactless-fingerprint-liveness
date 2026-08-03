# Liveness / PAD Module — Report

*(Fill this in after running `liveness_eval.py`, then export to PDF as `report.pdf`.)*

## 1. Dataset
What dataset did you use? How many LIVE and SPOOF samples total?

> _Answer here — e.g. "Option A self-collect: 30 live + 30 spoof images of my own fingertip."_

## 2. Backbone choice
Which CNN backbone did you choose and why?

> _Answer here — mention speed vs. accuracy tradeoff, mobile-deployment target._

## 3. Operating threshold
What threshold did you set? What is APCER at BPCER = 3%?

> _Pull these numbers from `eval_summary.json` → `operating_threshold`, `val_apcer_at_operating_threshold`._

## 4. EER
What is your EER?

> _From `eval_summary.json` → `eer_value` / `eer_threshold`._

## 5. Attack types
What attack types would fool your model? (printed photo vs. screen replay vs. 3D mold — which is hardest?)

> _Answer here — discuss which spoof types your ~30-image dataset actually covered, and which (e.g. 3D silicone mold) it never saw and therefore can't claim to defend against._

## 6. Why fix BPCER, not APCER
Why do we fix BPCER and not APCER when choosing the operating threshold?

> _Answer here — BPCER = user inconvenience (a cost we choose to accept), APCER = security risk (the thing we want to minimize once inconvenience is capped)._

## 7. With 3 months and a proper dataset
If you had 3 months and a proper dataset, what would you do differently?

> _Answer here — e.g. LivDet-scale data with real presentation attacks (silicone/gelatin molds, high-res prints, video replay), contactless-specific capture instead of contact-scanner substitutes, cross-device generalization testing, on-device quantized model + latency profiling on real mid-range Android hardware._
