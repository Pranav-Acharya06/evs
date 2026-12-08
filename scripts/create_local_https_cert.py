"""Create a self-signed LAN certificate for phone camera/GPS permissions."""
from __future__ import annotations

import argparse
import ipaddress
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ip", help="Laptop LAN IPv4 address, e.g. 192.168.0.9")
    parser.add_argument("--output", default=".local_certs")
    args = parser.parse_args()
    ip = ipaddress.ip_address(args.ip)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, str(ip))])
    cert = x509.CertificateBuilder().subject_name(subject).issuer_name(issuer).public_key(key.public_key()).serial_number(x509.random_serial_number()).not_valid_before(datetime.now(timezone.utc) - timedelta(minutes=1)).not_valid_after(datetime.now(timezone.utc) + timedelta(days=30)).add_extension(x509.SubjectAlternativeName([x509.IPAddress(ip)]), critical=False).sign(key, hashes.SHA256())
    (output / "key.pem").write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL, serialization.NoEncryption()))
    (output / "cert.pem").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    print(f"Created {output / 'cert.pem'} and {output / 'key.pem'}")


if __name__ == "__main__":
    main()
