"""
=============================================================================
BKPR IMAGIC File I/O Module
Equivalent to IMAGIC_File_IO.cpp and IMAGIC_File_IO.h
=============================================================================
"""

import struct
import numpy as np
from pathlib import Path

# ===== IMAGE HEADER STRUCTURE (1024 bytes) =====
class ImageHeaderIMAGIC:
    """IMAGIC file header (256 x 4-byte words)"""
    
    SIZE = 1024  # bytes
    
    def __init__(self):
        self.imn = 0              # 1
        self.ifol = 0             # 2
        self.ierror = 0           # 3
        self.nhfr = 0             # 4
        self.nmonth = 0           # 5
        self.nday = 0             # 6
        self.nyear = 0            # 7
        self.nhour = 0            # 8
        self.nminut = 0           # 9
        self.nsec = 0             # 10
        self.nbytes = 0           # 11
        self.npixel = 0           # 12
        self.ixlp = 0             # 13
        self.iylp = 0             # 14
        self.type = b"REAL"       # 15
        self.ixold = 0            # 16
        self.iyold = 0            # 17
        self.avdens = 0.0         # 18
        self.sigma = 0.0          # 19
        self.varia = 0.0          # 20
        self.oldav = 0.0          # 21
        self.max = 0.0            # 22
        self.min = 0.0            # 23
        self.complex = 0          # 24
        self.cxlength = 0.0       # 25
        self.cylength = 0.0       # 26
        self.czlength = 0.0       # 27
        self.calpha = 0.0         # 28
        self.cbeta = 0.0          # 29
        self.label = b""          # 30
        self.cgamma = 0.0         # 50
        self.mapc = 0             # 51
        self.mapr = 0             # 52
        self.maps = 0             # 53
        self.ispg = 0             # 54
        self.nxstart = 0          # 55
        self.nystart = 0          # 56
        self.nzstart = 0          # 57
        self.nxintv = 0           # 58
        self.nyintv = 0           # 59
        self.nzintv = 0           # 60
        self.izlp = 0             # 61
        self.i4lp = 0             # 62
        self.i5lp = 0             # 63
        self.i6lp = 0             # 64
        self.alpha = 0.0          # 65
        self.beta = 0.0           # 66
        self.gamma = 0.0          # 67
        self.imavers = 0          # 68
        self.realtype = 0         # 69
        self.buff = [0]*29        # 70
        self.readonly = 0         # 99
        self.angle = 0.0          # 100
        self.rcp = 0.0            # 101
        self.ixpeak = 0           # 102
        self.iypeak = 0           # 103
        self.ccc = 0.0            # 104
        self.errar = 0.0          # 105
        self.err3D = 0.0          # 106
        self.ref = 0              # 107
        self.classno = 0.0        # 108
        self.locold = 0.0         # 109
        self.oldavd = 0.0         # 110
        self.oldsigma = 0.0       # 111
        self.xshift = 0.0         # 112
        self.yshift = 0.0         # 113
        self.numcls = 0.0         # 114
        self.ovqual = 0.0         # 115
        self.eangle = 0.0         # 116
        self.exshift = 0.0        # 117
        self.eyshift = 0.0        # 118
        self.cmtotvar = 0.0       # 119
        self.informat = 0.0       # 120
        self.numeigen = 0         # 121
        self.niactive = 0         # 122
        self.resolx = 0.0         # 123
        self.resoly = 0.0         # 124
        self.resolz = 0.0         # 125
        self.alpha2 = 0.0         # 126
        self.beta2 = 0.0          # 127
        self.gamma2 = 0.0         # 128
        self.nmetric = 0.0        # 129
        self.actmsa = 0.0         # 130
        self.fdata2 = [0.0]*69    # 131
        self.history = [0]*57     # 200
    
    def pack(self):
        """Pack header to 1024-byte binary"""
        data = b""
        data += struct.pack("<i", self.imn)
        data += struct.pack("<i", self.ifol)
        data += struct.pack("<i", self.ierror)
        data += struct.pack("<i", self.nhfr)
        data += struct.pack("<i", self.nmonth)
        data += struct.pack("<i", self.nday)
        data += struct.pack("<i", self.nyear)
        data += struct.pack("<i", self.nhour)
        data += struct.pack("<i", self.nminut)
        data += struct.pack("<i", self.nsec)
        data += struct.pack("<i", self.nbytes)
        data += struct.pack("<i", self.npixel)
        data += struct.pack("<i", self.ixlp)
        data += struct.pack("<i", self.iylp)
        data += self.type[:4].ljust(4, b'\x00')
        data += struct.pack("<i", self.ixold)
        data += struct.pack("<i", self.iyold)
        data += struct.pack("<f", self.avdens)
        data += struct.pack("<f", self.sigma)
        data += struct.pack("<f", self.varia)
        data += struct.pack("<f", self.oldav)
        data += struct.pack("<f", self.max)
        data += struct.pack("<f", self.min)
        data += struct.pack("<i", self.complex)
        data += struct.pack("<f", self.cxlength)
        data += struct.pack("<f", self.cylength)
        data += struct.pack("<f", self.czlength)
        data += struct.pack("<f", self.calpha)
        data += struct.pack("<f", self.cbeta)
        data += self.label[:80].ljust(80, b'\x00')
        data += struct.pack("<f", self.cgamma)
        data += struct.pack("<i", self.mapc)
        data += struct.pack("<i", self.mapr)
        data += struct.pack("<i", self.maps)
        data += struct.pack("<i", self.ispg)
        data += struct.pack("<i", self.nxstart)
        data += struct.pack("<i", self.nystart)
        data += struct.pack("<i", self.nzstart)
        data += struct.pack("<i", self.nxintv)
        data += struct.pack("<i", self.nyintv)
        data += struct.pack("<i", self.nzintv)
        data += struct.pack("<i", self.izlp)
        data += struct.pack("<i", self.i4lp)
        data += struct.pack("<i", self.i5lp)
        data += struct.pack("<i", self.i6lp)
        data += struct.pack("<f", self.alpha)
        data += struct.pack("<f", self.beta)
        data += struct.pack("<f", self.gamma)
        data += struct.pack("<i", self.imavers)
        data += struct.pack("<i", self.realtype)
        for val in self.buff:
            data += struct.pack("<i", val)
        data += struct.pack("<i", self.readonly)
        data += struct.pack("<f", self.angle)
        data += struct.pack("<f", self.rcp)
        data += struct.pack("<i", self.ixpeak)
        data += struct.pack("<i", self.iypeak)
        data += struct.pack("<f", self.ccc)
        data += struct.pack("<f", self.errar)
        data += struct.pack("<f", self.err3D)
        data += struct.pack("<i", self.ref)
        data += struct.pack("<f", self.classno)
        data += struct.pack("<f", self.locold)
        data += struct.pack("<f", self.oldavd)
        data += struct.pack("<f", self.oldsigma)
        data += struct.pack("<f", self.xshift)
        data += struct.pack("<f", self.yshift)
        data += struct.pack("<f", self.numcls)
        data += struct.pack("<f", self.ovqual)
        data += struct.pack("<f", self.eangle)
        data += struct.pack("<f", self.exshift)
        data += struct.pack("<f", self.eyshift)
        data += struct.pack("<f", self.cmtotvar)
        data += struct.pack("<f", self.informat)
        data += struct.pack("<i", self.numeigen)
        data += struct.pack("<i", self.niactive)
        data += struct.pack("<f", self.resolx)
        data += struct.pack("<f", self.resoly)
        data += struct.pack("<f", self.resolz)
        data += struct.pack("<f", self.alpha2)
        data += struct.pack("<f", self.beta2)
        data += struct.pack("<f", self.gamma2)
        data += struct.pack("<f", self.nmetric)
        data += struct.pack("<f", self.actmsa)
        for val in self.fdata2:
            data += struct.pack("<f", val)
        for val in self.history:
            data += struct.pack("<i", val)
        
        if len(data) < 1024:
            data += b'\x00' * (1024 - len(data))
        return data[:1024]
    
    @classmethod
    def unpack(cls, data):
        """Unpack from 1024-byte binary"""
        obj = cls()
        offset = 0
        
        obj.imn, = struct.unpack_from("<i", data, offset); offset += 4
        obj.ifol, = struct.unpack_from("<i", data, offset); offset += 4
        obj.ierror, = struct.unpack_from("<i", data, offset); offset += 4
        obj.nhfr, = struct.unpack_from("<i", data, offset); offset += 4
        obj.nmonth, = struct.unpack_from("<i", data, offset); offset += 4
        obj.nday, = struct.unpack_from("<i", data, offset); offset += 4
        obj.nyear, = struct.unpack_from("<i", data, offset); offset += 4
        obj.nhour, = struct.unpack_from("<i", data, offset); offset += 4
        obj.nminut, = struct.unpack_from("<i", data, offset); offset += 4
        obj.nsec, = struct.unpack_from("<i", data, offset); offset += 4
        obj.nbytes, = struct.unpack_from("<i", data, offset); offset += 4
        obj.npixel, = struct.unpack_from("<i", data, offset); offset += 4
        obj.ixlp, = struct.unpack_from("<i", data, offset); offset += 4
        obj.iylp, = struct.unpack_from("<i", data, offset); offset += 4
        obj.type = data[offset:offset+4]; offset += 4
        obj.ixold, = struct.unpack_from("<i", data, offset); offset += 4
        obj.iyold, = struct.unpack_from("<i", data, offset); offset += 4
        obj.avdens, = struct.unpack_from("<f", data, offset); offset += 4
        obj.sigma, = struct.unpack_from("<f", data, offset); offset += 4
        obj.varia, = struct.unpack_from("<f", data, offset); offset += 4
        obj.oldav, = struct.unpack_from("<f", data, offset); offset += 4
        obj.max, = struct.unpack_from("<f", data, offset); offset += 4
        obj.min, = struct.unpack_from("<f", data, offset); offset += 4
        obj.complex, = struct.unpack_from("<i", data, offset); offset += 4
        obj.cxlength, = struct.unpack_from("<f", data, offset); offset += 4
        obj.cylength, = struct.unpack_from("<f", data, offset); offset += 4
        obj.czlength, = struct.unpack_from("<f", data, offset); offset += 4
        obj.calpha, = struct.unpack_from("<f", data, offset); offset += 4
        obj.cbeta, = struct.unpack_from("<f", data, offset); offset += 4
        obj.label = data[offset:offset+80]; offset += 80
        obj.cgamma, = struct.unpack_from("<f", data, offset); offset += 4
        obj.mapc, = struct.unpack_from("<i", data, offset); offset += 4
        obj.mapr, = struct.unpack_from("<i", data, offset); offset += 4
        obj.maps, = struct.unpack_from("<i", data, offset); offset += 4
        obj.ispg, = struct.unpack_from("<i", data, offset); offset += 4
        obj.nxstart, = struct.unpack_from("<i", data, offset); offset += 4
        obj.nystart, = struct.unpack_from("<i", data, offset); offset += 4
        obj.nzstart, = struct.unpack_from("<i", data, offset); offset += 4
        obj.nxintv, = struct.unpack_from("<i", data, offset); offset += 4
        obj.nyintv, = struct.unpack_from("<i", data, offset); offset += 4
        obj.nzintv, = struct.unpack_from("<i", data, offset); offset += 4
        obj.izlp, = struct.unpack_from("<i", data, offset); offset += 4
        obj.i4lp, = struct.unpack_from("<i", data, offset); offset += 4
        obj.i5lp, = struct.unpack_from("<i", data, offset); offset += 4
        obj.i6lp, = struct.unpack_from("<i", data, offset); offset += 4
        obj.alpha, = struct.unpack_from("<f", data, offset); offset += 4
        obj.beta, = struct.unpack_from("<f", data, offset); offset += 4
        obj.gamma, = struct.unpack_from("<f", data, offset); offset += 4
        obj.imavers, = struct.unpack_from("<i", data, offset); offset += 4
        obj.realtype, = struct.unpack_from("<i", data, offset); offset += 4
        for i in range(29):
            obj.buff[i], = struct.unpack_from("<i", data, offset); offset += 4
        obj.readonly, = struct.unpack_from("<i", data, offset); offset += 4
        obj.angle, = struct.unpack_from("<f", data, offset); offset += 4
        obj.rcp, = struct.unpack_from("<f", data, offset); offset += 4
        obj.ixpeak, = struct.unpack_from("<i", data, offset); offset += 4
        obj.iypeak, = struct.unpack_from("<i", data, offset); offset += 4
        obj.ccc, = struct.unpack_from("<f", data, offset); offset += 4
        obj.errar, = struct.unpack_from("<f", data, offset); offset += 4
        obj.err3D, = struct.unpack_from("<f", data, offset); offset += 4
        obj.ref, = struct.unpack_from("<i", data, offset); offset += 4
        obj.classno, = struct.unpack_from("<f", data, offset); offset += 4
        obj.locold, = struct.unpack_from("<f", data, offset); offset += 4
        obj.oldavd, = struct.unpack_from("<f", data, offset); offset += 4
        obj.oldsigma, = struct.unpack_from("<f", data, offset); offset += 4
        obj.xshift, = struct.unpack_from("<f", data, offset); offset += 4
        obj.yshift, = struct.unpack_from("<f", data, offset); offset += 4
        obj.numcls, = struct.unpack_from("<f", data, offset); offset += 4
        obj.ovqual, = struct.unpack_from("<f", data, offset); offset += 4
        obj.eangle, = struct.unpack_from("<f", data, offset); offset += 4
        obj.exshift, = struct.unpack_from("<f", data, offset); offset += 4
        obj.eyshift, = struct.unpack_from("<f", data, offset); offset += 4
        obj.cmtotvar, = struct.unpack_from("<f", data, offset); offset += 4
        obj.informat, = struct.unpack_from("<f", data, offset); offset += 4
        obj.numeigen, = struct.unpack_from("<i", data, offset); offset += 4
        obj.niactive, = struct.unpack_from("<i", data, offset); offset += 4
        obj.resolx, = struct.unpack_from("<f", data, offset); offset += 4
        obj.resoly, = struct.unpack_from("<f", data, offset); offset += 4
        obj.resolz, = struct.unpack_from("<f", data, offset); offset += 4
        obj.alpha2, = struct.unpack_from("<f", data, offset); offset += 4
        obj.beta2, = struct.unpack_from("<f", data, offset); offset += 4
        obj.gamma2, = struct.unpack_from("<f", data, offset); offset += 4
        obj.nmetric, = struct.unpack_from("<f", data, offset); offset += 4
        obj.actmsa, = struct.unpack_from("<f", data, offset); offset += 4
        for i in range(69):
            obj.fdata2[i], = struct.unpack_from("<f", data, offset); offset += 4
        for i in range(57):
            obj.history[i], = struct.unpack_from("<i", data, offset); offset += 4
        
        return obj

# ===== FILE I/O FUNCTIONS (from IMAGIC_File_IO.cpp) =====

def GetNumberOfBoxesIMAGIC(file_name):
    """Get number of images in IMAGIC file"""
    try:
        with open(file_name, "rb") as f:
            data = f.read(ImageHeaderIMAGIC.SIZE)
            if len(data) < ImageHeaderIMAGIC.SIZE:
                return 0
            header = ImageHeaderIMAGIC.unpack(data)
            return header.ifol + 1
    except Exception as e:
        print(f"***ERROR***: No such IMAGIC '.hed' file available [{file_name}].")
        return 0

def GetBoxWidthIMAGIC(file_name):
    """Get image width"""
    try:
        with open(file_name, "rb") as f:
            data = f.read(ImageHeaderIMAGIC.SIZE)
            if len(data) < ImageHeaderIMAGIC.SIZE:
                return 0
            header = ImageHeaderIMAGIC.unpack(data)
            n_boxes = header.ifol
            box_size = header.ixlp
            
            for i in range(n_boxes):
                data = f.read(ImageHeaderIMAGIC.SIZE)
                if len(data) < ImageHeaderIMAGIC.SIZE:
                    break
                header = ImageHeaderIMAGIC.unpack(data)
                if box_size != header.ixlp:
                    print(f"***ERROR***: IMAGIC file [{file_name}] contains different size boxes.")
                    return 0
            
            return box_size
    except Exception as e:
        print(f"***ERROR***: No such IMAGIC '.hed' file available [{file_name}].")
        return 0

def GetBoxHeightIMAGIC(file_name):
    """Get image height"""
    try:
        with open(file_name, "rb") as f:
            data = f.read(ImageHeaderIMAGIC.SIZE)
            if len(data) < ImageHeaderIMAGIC.SIZE:
                return 0
            header = ImageHeaderIMAGIC.unpack(data)
            n_boxes = header.ifol
            box_size = header.iylp
            
            for i in range(n_boxes):
                data = f.read(ImageHeaderIMAGIC.SIZE)
                if len(data) < ImageHeaderIMAGIC.SIZE:
                    break
                header = ImageHeaderIMAGIC.unpack(data)
                if box_size != header.iylp:
                    print(f"***ERROR***: IMAGIC file [{file_name}] contains different size boxes.")
                    return 0
            
            return box_size
    except Exception as e:
        print(f"***ERROR***: No such IMAGIC '.hed' file available [{file_name}].")
        return 0

def GetAngstromsPerPixelIMAGIC(file_name):
    """Get pixel resolution"""
    try:
        with open(file_name, "rb") as f:
            data = f.read(ImageHeaderIMAGIC.SIZE)
            if len(data) < ImageHeaderIMAGIC.SIZE:
                return 0.0
            header = ImageHeaderIMAGIC.unpack(data)
            return float(header.resolx)
    except:
        return 0.0

def CheckAnglesInHeaderIMAGIC(file_name):
    """Check if angles are present in header"""
    try:
        with open(file_name, "rb") as f:
            data = f.read(ImageHeaderIMAGIC.SIZE)
            if len(data) < ImageHeaderIMAGIC.SIZE:
                return False
            header = ImageHeaderIMAGIC.unpack(data)
            n_boxes = header.ifol
            
            counter = 0
            if header.alpha == 0.0 and header.beta == 0.0 and header.gamma == 0.0:
                counter += 1
            
            for i in range(n_boxes):
                data = f.read(ImageHeaderIMAGIC.SIZE)
                if len(data) < ImageHeaderIMAGIC.SIZE:
                    break
                header = ImageHeaderIMAGIC.unpack(data)
                if header.alpha == 0.0 and header.beta == 0.0 and header.gamma == 0.0:
                    counter += 1
            
            return counter != (n_boxes + 1)
    except:
        return False

def ReadHeaderIMAGIC(file_obj):
    """Read IMAGIC header from file"""
    data = file_obj.read(ImageHeaderIMAGIC.SIZE)
    if len(data) < ImageHeaderIMAGIC.SIZE:
        return None
    return ImageHeaderIMAGIC.unpack(data)

def ReadAnglesFromHeaderIMAGIC(header):
    """Extract angles from header"""
    return [float(header.alpha), float(header.beta), float(header.gamma)]

def ReadAnglesFromPltIMAGIC(file_obj):
    """Read angles from PLT file (3-column format)"""
    line = file_obj.readline()
    if not line:
        return None
    parts = line.strip().split()
    if len(parts) < 3:
        return None
    try:
        return [float(parts[0]), float(parts[1]), float(parts[2])]
    except:
        return None

def ReadImageIMAGIC(img_file, pad_sx, pad_sy, box_size, img_size, img_type=None, endian="<"):
    """Read 2D image from IMAGIC file"""
    # CORRECTION BUG 2 : fftw_complex = double[2] = complex128
    image = np.zeros((box_size, box_size), dtype=np.complex128)
    
    for j in range(box_size - pad_sy, pad_sy, -1):
        for i in range(pad_sx, box_size - pad_sx):
            bytes_data = img_file.read(4)
            if len(bytes_data) < 4:
                return None
            # CORRECTION BUG 7 : format conditionnel comme en C++
            # C++ : if (type[0]=='R' && type[3]=='L') -> float, else -> int
            if img_type is not None and img_type[0:1] == b'R' and img_type[3:4] == b'L':
                intensity, = struct.unpack(f"{endian}f", bytes_data)
            else:
                intensity, = struct.unpack(f"{endian}i", bytes_data)
            image[j, i] = complex(intensity, 0.0)
    
    return image

def ReadWeight(file_obj):
    """Read weight from weights file"""
    line = file_obj.readline()
    if not line:
        return None
    parts = line.strip().split()
    if len(parts) < 4:
        return None
    try:
        return float(parts[3])
    except:
        return None

def WriteMapIMAGIC(file_name, map_data):
    """Write 3D map to IMAGIC format"""
    map_size = round(len(map_data) ** (1/3))
    
    # Normalize
    min_val = np.min(map_data)
    max_val = np.max(map_data)
    integral = np.sum(map_data)
    integral_2 = np.sum(map_data ** 2)
    n_pixels = len(map_data)
    
    average = integral / n_pixels
    stdev = np.sqrt((integral_2 - integral*integral/n_pixels) / (n_pixels - 1))
    
    map_data = (map_data - average) / stdev
    
    img_name = f"{file_name}.img"
    hed_name = f"{file_name}.hed"
    
    with open(img_name, "wb") as img_f, open(hed_name, "wb") as hed_f:
        for i in range(map_size):
            header = ImageHeaderIMAGIC()
            header.imn = i
            header.ifol = map_size - 1 if i == 0 else 0
            header.nhfr = 1
            header.nmonth = 1
            header.nday = 1
            header.nyear = 2004
            header.nhour = 1
            header.nminut = 1
            header.nsec = 1
            header.npixel = map_size * map_size
            header.ixlp = map_size
            header.iylp = map_size
            header.type = b"REAL"
            header.izlp = map_size
            header.imavers = 20050406
            header.realtype = 1
            
            hed_f.write(header.pack())
            
            for j in range(map_size):
                for k in range(map_size):
                    idx = j + map_size*k + i*map_size*map_size
                    val = float(map_data[idx])
                    img_f.write(struct.pack("<f", val))

def WriteImageIMAGIC(file_obj_hed, file_obj_img, reprojection, angles, img_n_pixels, img_sx, img_sy, pad_sx, pad_sy, box_size, error_3d):
    """Write reprojection image"""
    header = ImageHeaderIMAGIC()
    header.type = b"REAL"
    header.ixlp = img_sx
    header.iylp = img_sy
    header.npixel = img_n_pixels
    header.alpha = float(angles[0])
    header.beta = float(angles[1])
    header.gamma = float(angles[2])
    header.alpha2 = float(angles[0])
    header.beta2 = float(angles[1])
    header.gamma2 = float(angles[2])
    header.err3D = float(error_3d)
    header.imavers = 20050406
    
    file_obj_hed.write(header.pack())
    
    for j in range(box_size - pad_sy - 1, pad_sy - 1, -1):
        for i in range(pad_sx, box_size - pad_sx):
            val = float(reprojection[j, i].real)
            file_obj_img.write(struct.pack("<f", val))

def WriteErr3dIMAGIC(file_obj_hed, err3d):
    """Write error value to header"""
    # Read, modify, write
    pos = file_obj_hed.tell()
    file_obj_hed.seek(pos - ImageHeaderIMAGIC.SIZE)
    data = file_obj_hed.read(ImageHeaderIMAGIC.SIZE)
    header = ImageHeaderIMAGIC.unpack(data)
    header.err3D = float(err3d)
    file_obj_hed.seek(pos - ImageHeaderIMAGIC.SIZE)
    file_obj_hed.write(header.pack())

# EOF
