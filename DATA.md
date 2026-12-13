# Data and run-level records

The 42,072 run-level records (about 1.05 GB) are distributed as a release asset rather than
committed to this repository, because they exceed the repository size guidelines.

Download them from the **Releases** page of this repository, or from the permanent DOI once
the associated manuscript is accepted.

After downloading `CSM-Evolve_data_archive.zip`:

```bash
unzip CSM-Evolve_data_archive.zip
# this creates data/raw/*.zip, data/MANIFEST.json, DATA_README.md, LICENSE,
# and CSM-Evolve_release_package_code_and_manifest.zip
python -B scripts/verify_release.py --with-data
```

`--with-data` checks all 42,072 records against their recorded SHA-256 and size.
Without the archives, `python -B scripts/verify_release.py` checks the 692 source hashes,
569 Python files, the JSON syntax, and the demonstration inputs.

See `DATA_README.md` inside the archive for the per-module description of the records.
