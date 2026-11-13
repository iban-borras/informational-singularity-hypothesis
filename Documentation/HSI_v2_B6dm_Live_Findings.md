# B6dm — predicció contextual preparada; certificació incompleta

2026-11-06. Les12 cohorts prefixades sumen922 llocs-cohort;874 estan coberts pels catàlegs vinculats i48 no hi consten. Totes fallen la porta de cobertura: **zero tiratges, zero prediccions i zero scores originals calculats**. No s’ha provat encara la capacitat predictiva del model contingut–camí B22→B23/B24.

El contracte fixa afinitats `n_B22(g,c)+1`, controls uniforme/zero/constant, dos lots512, suport J20 i portes ESS. El predictor només rep marges separats i contextos anònims. Set proves sintètiques i revisió interna aprovades; ordre coordenat congelat, sense prometre invariància de l’estimació finita sota reordenació.

La falta és dels catàlegs utilitzats, no inexistència demostrada de certificats en l’arxiu. No eliminar les48 entrades, no interpretar la falta de cobertura com a fracàs predictiu. Proposta: localitzar primer evidència guardada compatible amb els mateixos llocs i preparar certificació dirigida només si cal. Graf de dependències provisional, sense independència històrica demostrada.

- Canonical: `../../docs/HSI_v2_B6dm_Context_Prediction_Preparation_Readout_20261106.md`
- Contract: `../../docs/prereg/HSI_v2_B6dm_Context_Prediction_Preparation_v0.1.md`
- Results: `../results/hsi_v2/context_prediction_preparation/B22_train_B23_B24_forecasts_20261106/`
- Runner: `../hsi_v2_b_context_prediction_preparation.py`

Run37,891s;92,891s amb prior55s; RSS239.054.848bytes. Rebut final inclou tancament i auditoria. No nous payloads, certificats, H/P o manuscrit.
