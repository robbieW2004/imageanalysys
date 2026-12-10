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
cv.imwrite("plain.jpg", img, [cv.IMWRITE_JPEG_QUALITY, 80])
manifest = {
    "claim_generator_info": [{"name": "Sherloq test generator", "version": "1.0"}],
    "title": "signed.jpg",
    "format": "image/jpeg",
    "assertions": [
        {"label": "c2pa.actions", "data": {"actions": [
            {"action": "c2pa.created", "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture"},
            {"action": "c2pa.color_adjustments", "softwareAgent": {"name": "Test Editor"}},
        ]}},
    ],
}
b = c2pa.Builder(json.dumps(manifest))
with open("plain.jpg", "rb") as src, open("signed.jpg", "w+b") as dst:
    b.sign(signer, "image/jpeg", src, dst)
manifest2 = dict(manifest, title="ai.jpg")
manifest2["assertions"] = [{"label": "c2pa.actions", "data": {"actions": [
    {"action": "c2pa.created", "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia", "softwareAgent": {"name": "Some Image Model"}}]}}]
b2 = c2pa.Builder(json.dumps(manifest2))
with open("plain.jpg", "rb") as src, open("ai.jpg", "w+b") as dst:
    b2.sign(signer, "image/jpeg", src, dst)
# tamper: change pixels after signing by re-encoding the image data but keeping APP11
data = open("signed.jpg", "rb").read()
print("signed bytes", len(data))


