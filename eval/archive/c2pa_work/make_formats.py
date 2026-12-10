import datetime, json, sys
import numpy as np, cv2 as cv
from cryptography import x509
from cryptography.x509.oid import NameOID, ExtendedKeyUsageOID, ObjectIdentifier
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
import c2pa

def name(cn):
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn), x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Sherloq Test")])
now = datetime.datetime.now(datetime.timezone.utc)
ca_key = ec.generate_private_key(ec.SECP256R1())
ca = (x509.CertificateBuilder().subject_name(name("Test Root CA")).issuer_name(name("Test Root CA"))
      .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
      .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=3650))
      .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
      .add_extension(x509.KeyUsage(False, False, False, False, False, True, True, False, False), critical=True)
      .sign(ca_key, hashes.SHA256()))
ee_key = ec.generate_private_key(ec.SECP256R1())
ee = (x509.CertificateBuilder().subject_name(name("Test Signer")).issuer_name(ca.subject)
      .public_key(ee_key.public_key()).serial_number(x509.random_serial_number())
      .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=365))
      .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
      .add_extension(x509.KeyUsage(True, False, False, False, False, False, False, False, False), critical=True)
      .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.EMAIL_PROTECTION]), critical=False)
      .add_extension(x509.SubjectKeyIdentifier.from_public_key(ee_key.public_key()), critical=False)
      .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
      .sign(ca_key, hashes.SHA256()))
chain = ee.public_bytes(serialization.Encoding.PEM) + ca.public_bytes(serialization.Encoding.PEM)
key = ee_key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
info = c2pa.C2paSignerInfo(b"es256", chain, key, None)
signer = c2pa.Signer.from_info(info)


rng = np.random.default_rng(0)
img = cv.resize(rng.uniform(0, 255, (12, 16, 3)).astype(np.uint8), (96, 64), interpolation=cv.INTER_CUBIC)
cv.imwrite("plain.png", img); cv.imwrite("plain.webp", img, [cv.IMWRITE_WEBP_QUALITY, 90]); cv.imwrite("plain.tif", img)
for ext, mime in (("png", "image/png"), ("webp", "image/webp"), ("tif", "image/tiff")):
    m = {"claim_generator_info": [{"name": "Sherloq test generator", "version": "1.0"}], "title": f"signed.{ext}", "format": mime,
         "assertions": [{"label": "c2pa.actions", "data": {"actions": [{"action": "c2pa.created", "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture"}]}}]}
    b = c2pa.Builder(json.dumps(m))
    with open(f"plain.{ext}", "rb") as src, open(f"signed.{ext}", "w+b") as dst:
        b.sign(signer, mime, src, dst)
    r = json.loads(c2pa.Reader(mime, open(f"signed.{ext}", "rb")).json())
    am = r["manifests"][r["active_manifest"]]
    print(ext, [s.get("code") for s in r.get("validation_status", [])], [a["label"] for a in am["assertions"]])
