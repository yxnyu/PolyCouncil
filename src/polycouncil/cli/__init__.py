"""Command-line entry points (registered as console_scripts in pyproject.toml).

Available commands after `pip install -e .`:
  polycouncil-council     run_polycouncil_pipeline.main
  polycouncil-api-demo    run_council_api_demo.main
  polycouncil-train       importance.train_xgb_importance.main
  polycouncil-map         importance.map_xgb_importance_to_substructures.main
  polycouncil-gen-prompt  importance.generate_importance_mechanism_md.main
  polycouncil-report      postprocess.generate_polycouncil_report.main
  polycouncil-md2pdf      utils.md_to_pdf.main
"""
