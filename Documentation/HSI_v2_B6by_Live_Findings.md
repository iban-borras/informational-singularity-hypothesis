# B6by A — sense contrast informatiu en el suport comú guardat

2026-11-02. Cerca exhaustiva de subconjunts amb iguals inventaris separats de paraules literals i camins de dependències de rang, dins de cada quart/procedència, entre B22/B23/B24. Cohorts 1 i 2 separades; cap cerca nova de fonts.

| Triple | Grups originals per iteració | Màxim comú | Estat |
|---|---:|---:|---|
| Cohort 1 | 32 | 0 | Sense suport comú |
| Cohort 2 | 32 | 1 | Distribució puntual, no informativa |

L'únic grup, al quart 3/còpia 2, té W=67, Z=27, R=0 i camí `(2,5,4,false)`. IDs: B22 c1s19, B23 c1s22, B24 c1s19. Mateix literal de 121 caràcters; no es deduïx identitat de llinatge. Residu zero i CDF inclusiva 1 són forçats per la falta de variació, no una desaparició informativa de l'efecte.

Tots els blocs només tenen la firma buida, excepte eixe singleton; cap altra firma màxima o subconjunt més petit conserva un contrast informatiu. La regla de desempat no explica el fracàs de cobertura. **La pregunta sobre composició versus associació continua oberta.** El resultat no és una absència de suport en les fonts completes, una explicació causal o un zero estimat. Els residus anteriors de les cohorts completes queden intactes.

El camí de rangs determina R però no iguala tot l'arbre exterior. Les fonts i els certificats anteriors aporten la veritat del context; no s'han revalidat les fonts independentment en esta etapa. Els inventaris no igualen les parelles contingut-context: les fixtures amb associacions oposades confirmen que el mètode podria distingir-les si hi haguera suport.

474 tests passen; 169 identitats congelades amb 165 predecessores intactes. Verificador: 3.952 subconjunts, 6 permutacions puntuals de blocs i 24 coeficients comprovats. Temps total 1,172 s; RSS màxima mostrejada 46,9 MiB; cap sostre assolit. Error inicial d'expectativa d'un test corregit amb l'abast de verificació explícit; codi de producció sense canvi. Revisió interna, cap PASS extern. Zero noves descodificacions/P/H/intervencions.

Readout canònic: `../../docs/HSI_v2_B6by_Common_Inventory_Comparison_Readout_20261102.md`. Base: `results/hsi_v2/common_inventory_comparison/`. Runs: `B22_B23_B24_matched_20261102/{match,verify}/`. Report, figura de cobertura i paquet: `readout_20261102/`.

Recomanació pendent: preparar una cerca nova i acotada de suport comú abans de seleccionar cohorts, amb variació possible de pes i abast dins d'algun bloc compartit. No seleccionar pel residu ni relaxar després les igualacions. Cap nova etapa iniciada. STOP; Next: Iban.
