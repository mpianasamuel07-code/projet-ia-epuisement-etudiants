# test/conftest.py
# Ces trois fichiers sont des scripts à lancer à la main (ils appellent l'API qui tourne ou lisent le CSV).
# Pytest ne doit pas les exécuter à la collecte : sinon « python -m pytest test » échoue avant le premier test.
collect_ignore = ["test_request.py", "test.py", "client_streamlit.py"]
