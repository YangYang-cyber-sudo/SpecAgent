# Corn M5 moisture research preview

Apply the patch to the matching `SPECAGENT_SINGLE_AGENT_E2E_V1` project. Do not replace the existing M5 model, source registry, `m5_candidate.py`, OOD reference or formal prediction gates. Confirm their hashes and use a separate working directory.

The existing adapter requires Python 3.10.20, numpy 2.1.3, scipy 1.14.1, scikit-learn 1.7.2 and joblib 1.5.3 or 1.6.0. Matplotlib is required for figures. Run these commands from the project root using the already verified environment, not a different system interpreter:

```powershell
& <python-3.10.20> -m unittest -v test_m5_research_preview
& <python-3.10.20> -m webapp.m5_research_preview --input examples/M5_P07_REAL_SPECTRUM.csv --output <new-output-directory>
```

The output directory must not already exist. Alternatively start the existing web application and use the **M5 研究预览** button on the existing upload dialog. The source is checked against the existing historical-source evidence, so a new unverified sample is not approved just because its channel count or self-declared instrument matches.

If the source, runtime, axis, model hashes, original OOD checks, or original candidate review fail, the result is ABSTAIN, with no prediction or derived prediction figures. This preview cannot approve or alter formal deployment. It calls no LLM and performs no model fit. The SG0 plot is calculated separately for display; the prediction receives the original stored spectrum and executes SG0 only inside the saved model.

For the P07 replay, the existing source/identity evidence places it outside the 64 training IDs but in the historical retained set. It is a technical replay, not an independent blind test. No target label is accessed by the preview. The published evidence supports absorbance-type `log(1/R)` and a percent unit, not the dataset's moisture basis. `DRY_BASIS` is explicitly user-declared and not independently verified; no wet/dry conversion is performed. See `M5_LITERATURE_EVIDENCE_APPENDIX.md` before interpreting the value.
