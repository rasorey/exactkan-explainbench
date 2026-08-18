# Entorno confirmatorio ACSIncome

`acs-confirmatory.in` fija las dependencias directas del estudio y
`acs-confirmatory-macos-arm64.lock` fija también todas las dependencias
transitivas y sus hashes SHA-256. El lock se resolvió con Python 3.13,
`pip-tools 7.5.1` y `pip 25.2`, y después se verificó desde un entorno vacío
con:

```bash
python -m pip install --require-hashes \
  -r requirements/acs-confirmatory-macos-arm64.lock
```

La ejecución confirmatoria no acepta una resolución nueva. Usa exactamente
los bytes del lock y el entorno descrito en
`benchmark/environments/acs_confirmatory_macos_arm64.json`. Cualquier cambio
de versión, plataforma, intérprete o lock invalida el sello y exige una
enmienda fechada antes de abrir evaluación.
