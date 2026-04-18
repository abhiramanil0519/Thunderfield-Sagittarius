#!/usr/bin/env bash
# Probe which upstream source releases are reachable (HEAD requests / remote tag listing only).
for spec in 2022:3400000 2023:3410000 2023:3420000 2023:3430000 2023:3440000 2024:3450000 \
            2024:3460000 2024:3470000 2025:3480000 2025:3490000 2025:3500000; do
  y="${spec%%:*}"; v="${spec##*:}"
  code=$(curl -s -o /dev/null -w '%{http_code}' -I "https://www.sqlite.org/$y/sqlite-amalgamation-$v.zip")
  echo "sqlite $v ($y): $code"
done
echo "--- mbedtls tags"; git ls-remote --tags https://github.com/Mbed-TLS/mbedtls.git 'v3.*' | grep -v '\^{}' | awk '{print $2}' | sed 's#refs/tags/##' | sort -V | tr '\n' ' '; echo
echo "--- libxml2 tags"; git ls-remote --tags https://github.com/GNOME/libxml2.git 'v2.1*' | grep -v '\^{}' | awk '{print $2}' | sed 's#refs/tags/##' | grep -v rc | sort -V | tr '\n' ' '; echo
echo "--- curl tags"; git ls-remote --tags https://github.com/curl/curl.git 'curl-8_*' | grep -v '\^{}' | awk '{print $2}' | sed 's#refs/tags/##' | sort -V | tr '\n' ' '; echo
