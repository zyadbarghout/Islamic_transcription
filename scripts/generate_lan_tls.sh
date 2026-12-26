#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
CERT_DIR="$ROOT/data/certs"
CA_KEY="$CERT_DIR/venue-ca.key"
CA_CERT="$CERT_DIR/venue-ca.crt"
SERVER_KEY="$CERT_DIR/venue-server.key"
SERVER_CERT="$CERT_DIR/venue-server.crt"
ADDRESS_MARKER="$CERT_DIR/venue-server-address.txt"
OPENSSL_BIN=${OPENSSL_BIN:-/usr/bin/openssl}

LAN_ADDRESS=${VENUE_LAN_ADDRESS:-}
if [ -z "$LAN_ADDRESS" ] && [ "$(uname -s)" = "Linux" ]; then
  # WSL2 in mirrored networking mode sees the Windows PC's LAN address here.
  LAN_ADDRESS=$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for (i = 1; i < NF; i++) if ($i == "src") {print $(i + 1); exit}}')
elif [ -z "$LAN_ADDRESS" ]; then
  DEFAULT_INTERFACE=$(/sbin/route -n get default 2>/dev/null | awk '/interface:/{print $2; exit}')
  if [ -n "$DEFAULT_INTERFACE" ]; then
    LAN_ADDRESS=$(/usr/sbin/ipconfig getifaddr "$DEFAULT_INTERFACE" 2>/dev/null || true)
  fi
  if [ -z "$LAN_ADDRESS" ]; then
    for INTERFACE_NAME in en0 en1 en2 en3 en4 en5; do
      LAN_ADDRESS=$(/usr/sbin/ipconfig getifaddr "$INTERFACE_NAME" 2>/dev/null || true)
      [ -n "$LAN_ADDRESS" ] && break
    done
  fi
fi
if [ -z "$LAN_ADDRESS" ]; then
  echo "Could not detect an active IPv4 LAN or hotspot address." >&2
  exit 1
fi

mkdir -p "$CERT_DIR"
chmod 700 "$CERT_DIR"

if [ ! -s "$CA_KEY" ] || [ ! -s "$CA_CERT" ]; then
  "$OPENSSL_BIN" genrsa -out "$CA_KEY" 3072 >/dev/null 2>&1
  chmod 600 "$CA_KEY"
  "$OPENSSL_BIN" req -x509 -new -sha256 \
    -key "$CA_KEY" \
    -days 3650 \
    -subj "/CN=Bayan Venue Local CA/O=Bayan Live Captions" \
    -addext "basicConstraints=critical,CA:TRUE" \
    -addext "keyUsage=critical,keyCertSign,cRLSign" \
    -addext "subjectKeyIdentifier=hash" \
    -out "$CA_CERT"
fi

CURRENT_ADDRESS=""
if [ -s "$ADDRESS_MARKER" ]; then
  CURRENT_ADDRESS=$(sed -n '1p' "$ADDRESS_MARKER")
fi
REGENERATE=false
if [ ! -s "$SERVER_KEY" ] || [ ! -s "$SERVER_CERT" ]; then
  REGENERATE=true
elif [ "$CURRENT_ADDRESS" != "$LAN_ADDRESS" ]; then
  REGENERATE=true
elif ! "$OPENSSL_BIN" x509 -checkend 604800 -noout -in "$SERVER_CERT" >/dev/null 2>&1; then
  REGENERATE=true
fi

if [ "$REGENERATE" = true ]; then
  TEMP_DIR=$(mktemp -d "$CERT_DIR/generate.XXXXXX")
  trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
  "$OPENSSL_BIN" genrsa -out "$TEMP_DIR/server.key" 2048 >/dev/null 2>&1
  "$OPENSSL_BIN" req -new -sha256 \
    -key "$TEMP_DIR/server.key" \
    -subj "/CN=$LAN_ADDRESS/O=Bayan Live Captions" \
    -out "$TEMP_DIR/server.csr"
  {
    echo "basicConstraints=critical,CA:FALSE"
    echo "keyUsage=critical,digitalSignature,keyEncipherment"
    echo "extendedKeyUsage=serverAuth"
    echo "subjectAltName=IP:$LAN_ADDRESS,IP:127.0.0.1,DNS:localhost"
    echo "subjectKeyIdentifier=hash"
    echo "authorityKeyIdentifier=keyid,issuer"
  } > "$TEMP_DIR/server.ext"
  "$OPENSSL_BIN" x509 -req -sha256 \
    -in "$TEMP_DIR/server.csr" \
    -CA "$CA_CERT" \
    -CAkey "$CA_KEY" \
    -CAcreateserial \
    -days 397 \
    -extfile "$TEMP_DIR/server.ext" \
    -out "$TEMP_DIR/server.crt" >/dev/null 2>&1
  chmod 600 "$TEMP_DIR/server.key"
  mv "$TEMP_DIR/server.key" "$SERVER_KEY"
  mv "$TEMP_DIR/server.crt" "$SERVER_CERT"
  printf '%s\n' "$LAN_ADDRESS" > "$ADDRESS_MARKER"
fi

printf '%s\n' "$LAN_ADDRESS"
