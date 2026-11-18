# FactoryMind v2: Unseen Industrial Maintenance Text Inference Comparison

> **Safety Notice**: Outputs are automated text-classification predictions for industrial maintenance ticket routing and defect triage only, not automated equipment control commands or safety shutdowns.

| Unseen Maintenance Ticket                                                                         | Linear SVM   | Multinomial Naive Bayes   | Simple RNN   | Bidirectional LSTM   | Bidirectional GRU   |
|:--------------------------------------------------------------------------------------------------|:-------------|:--------------------------|:-------------|:---------------------|:--------------------|
| الـ torque sensor فيه drift عالي والـ reading معدية 5.8 Nm على capper line 2.                     | C1           | C1                        | C1           | C1                   | C1                  |
| انحشار في شريط الليبل وتوقف محرك سحب الملصقات في المحطة الرابعة.                                  | C2           | C2                        | C4           | C2                   | C2                  |
| Fill level variation observed across bottles: nozzle 4 is dispensing 480ml instead of 500ml.      | C3           | C3                        | C1           | C3                   | C3                  |
| تقرير صيانة خط 3: انحراف في كاليبريشن حساس الفحص البصري vision inspection ومطلوب إعادة ضبط.       | C4           | C4                        | C4           | C4                   | C4                  |
| انحراف في تركيب الأغطية على خط التعبئة ورؤوس الغلق تضغط بميل على الفوهة.                          | C0           | C0                        | C4           | C3                   | C5                  |
| Intermittent high-frequency mechanical vibration detected near the main packaging conveyor motor. | C5           | C5                        | C2           | C5                   | C5                  |
| لا يوجد أي انحراف في عزم الربط والحرارة طبيعية لكن شريط الليبل تمزق داخل وحدة التغذية.            | C1           | C2                        | C4           | C1                   | C1                  |
| مستوى التعبئة سليم تماما وبدون تباين لكن الأغطية تسقط غير مستوية في ممر الإنزلاق.                 | C3           | C3                        | C4           | C3                   | C3                  |

### Predicted Defect Mapping Reference:
- **C0**: Cap misalignment (capping head mechanical skew)
- **C1**: Torque drift (capping servo motor calibration)
- **C2**: Label-feed jam (optical sensor drift / paper tension)
- **C3**: Fill-level variation (dispenser valve pressure / nozzle dosing)
- **C4**: Inspection calibration drift (vision camera illumination / thresholds)
- **C5**: Other / Undeterminable (intermittent vibration, electrical noise)

> *Outputs are automated text-classification predictions for industrial maintenance ticket routing and defect triage only, not automated equipment control commands or safety shutdowns.*