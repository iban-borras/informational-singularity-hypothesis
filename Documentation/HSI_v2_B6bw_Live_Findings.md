# B6bw — trasllat B23 complet

2026-11-02. Dues cohorts noves de 32 grups sota la mateixa regla B6bu, certificats positius i quatre lleis Q/QP verificades. Clau de selecció amb profunditat 23; cap reemplaçament, relaxació o canvi de null.

| Cohort B23 | G_W original | Massa Q | Massa QP | Residu G respecte a QP |
|---|---:|---:|---:|---:|
|1|−0,066515|24,7660%|37,3674%|−0,028913|
|2|−0,010830|37,4006%|37,5800%|−0,017175|

El canvi de centre QP−Q continua sent negatiu, però menor en estos conjunts B23: −0,028175 i −0,000170 en unitats G, davant −0,146773 i −0,049341 de les cohorts B22. Els residus després de QP són ara negatius; els de B22 eren positius. No hi ha un signe residual estable en estos quatre conjunts ni originals prop dels extrems QP. Són posicions descriptives finites, no p-valors HSI o cohorts independents.

La identitat retrospectiva del canvi de mitjana per a dos blocs és `n_A*n_B/(n_A+n_B)` multiplicat per la diferència de les mitjanes W i la de les mitjanes R. Al segon quart de la cohort 2, les mitjanes R són iguals i el canvi de centre és zero, encara que els pesos siguen diferents. Identitat general, no nova llei HSI. Els histogrames poden continuar canviant amb una mitjana igual.

Viabilitat: 64 admissions en 68 intents, 701.395.073 ocurrències locals indexades; procedències 11/12/9 i 12/11/9; 23 contextos protegits per cohort. 64 objectius, 12 textos diferents, 46 coordenades canòniques protegides i 18 objectius fora de les dues còpies, sense independència atribuïda. 110 llocs de suport; 708 P locals i 2.792 comprovacions de resum de font. Còpies B23 comparades exactament amb l'artefacte retingut B22.

441 tests passen; 161 identitats congelades, 157 predecessores intactes. 5.148 bins i 155 comprovacions coincideixen, amb 494.096 permutacions etiquetades i polinomis enters. 26,595 s acumulats, 421,3 MiB màxim mostrejat; cap límit assolit. Error inicial d'import del fixture corregit abans del freeze; cap adaptació als resultats. Revisió interna sota dispensa de Grace, cap PASS extern. Cap P global/H/intervenció/B24.

Readout canònic: `../../docs/HSI_v2_B6bw_Cohort_Scale_Transfer_Readout_20261102.md`. Base: `results/hsi_v2/cohort_scale_transfer/`; fases en `B23_Q_QP_20261102/`, report i paquet en `readout_20261102/`. Figura: `B22_B23_conditional_comparison.png`.

Recomanació pendent: completar B24 amb la mateixa regla, primer resolent la viabilitat de lectura exacta del seu binari, que supera el parser independent de 16 MiB actual. No s'ha ampliat cap límit ni executat B24. Cohorts noves per iteració, no seguiment dels mateixos llinatges. STOP després de B6bw; Next: Iban.
