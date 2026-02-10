import torch.quantization
from torch.quantization import quantize_fx

def prepare_qat_model(model, data_loader):
    model.eval()
    
    # 1. Konfigurasi Qconfig
    # Menggunakan backend 'fbgemm' (untuk server/x86) atau 'qnnpack' (untuk mobile/ARM)
    qconfig = torch.quantization.get_default_qat_qconfig('qnnpack')
    
    # 2. Fuse Modules (Penggabungan Layer)
    # Menggabungkan Conv+BN+ReLU menjadi satu operasi untuk efisiensi
    # (Dilakukan otomatis oleh library Ultralytics/PyTorch)
    
    # 3. Prepare QAT
    # Menyisipkan observer untuk kalibrasi range min-max
    model_qat = torch.quantization.prepare_qat(model, mapping=None)
    
    # 4. Kalibrasi Awal (Feed Forward satu epoch)
    with torch.no_grad():
        for images, targets in data_loader:
            model_qat(images)
            break # Cukup beberapa batch untuk inisialisasi range
            
    return model_qat
