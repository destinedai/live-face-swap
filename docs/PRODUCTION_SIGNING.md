# Production signing — DestinedFX Live Face Swap

The customer APK must be signed with the permanent production key.
Debug-signed builds cannot be upgraded by production-signed builds
(signature mismatch), so this key is the app's identity for life.

## Rules

- The keystore file and its passwords are **never** committed to git,
  printed in logs, or pasted into chat/issues.
- `app/build.gradle.kts` reads credentials from environment variables
  (`KEYSTORE_PATH`, `KEYSTORE_PASSWORD`, `KEY_ALIAS`, `KEY_PASSWORD`)
  or a gitignored `keystore.properties` (see `keystore.properties.example`).
  With neither present, the release build is unsigned — never silently
  debug-signed.
- Back up the keystore **and** passwords offline in two separate places.
  Losing them means the app can never be updated again.

## CI (GitHub Actions)

Repository → Settings → Secrets and variables → Actions. Add:

- `KEYSTORE_BASE64` — base64 of the keystore file
  (`base64 -w0 release.keystore`)
- `KEYSTORE_PASSWORD`
- `KEY_ALIAS`
- `KEY_PASSWORD`

The workflow decodes the keystore to a temporary file, exports the
environment variables above, runs `assembleRelease`, and publishes the
signed APKs. Only the repository owner can add these secrets.

## Verifying a build

```
apksigner verify --print-certs app-arm64-v8a-release.apk
aapt2 dump badging app-arm64-v8a-release.apk | grep -i debuggable   # must be absent/false
```

Compare the SHA-256 certificate fingerprint with the owner's record
before publishing any release.
