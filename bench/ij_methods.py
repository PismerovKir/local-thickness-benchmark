"""ImageJ/Fiji-based local thickness implementations, driven via pyimagej.

Uses the Fiji installation set in methods.py (FIJI), with its bundled JDK.
All wrappers return local thickness as DIAMETER in voxels (float32), z-y-x.
Timing covers only the plugin call; numpy <-> ImagePlus conversion is excluded.
"""
import glob
import os
import time

import numpy as np

_ij = None


def ij():
    global _ij
    if _ij is None:
        import imagej
        import scyjava
        from methods import FIJI      # all paths are set in methods.py
        if not FIJI:
            raise RuntimeError("Fiji not found: unpack it into tools/ (see README)")
        # Use Fiji's bundled JDK 21. Otherwise scyjava may pick a Java 11 it
        # fetched into ~/.cache/cjdk, and Fiji jars built for Java 21 fail to load.
        jdks = sorted(glob.glob(os.path.join(FIJI, "java", "*", "*", "bin", "java")) +
                      glob.glob(os.path.join(FIJI, "java", "*", "bin", "java")))
        if not jdks:
            raise RuntimeError(f"no JDK found inside {FIJI}/java")
        java_home = os.path.dirname(os.path.dirname(jdks[-1]))
        os.environ["JAVA_HOME"] = java_home
        os.environ["PATH"] = os.path.join(java_home, "bin") + os.pathsep + os.environ["PATH"]
        # fetch="never" crashes pyimagej 1.8.0 (_guess_java_version: UnboundLocalError),
        # so use "auto": prefer the JDK from JAVA_HOME, and say it is Java 21.
        scyjava.config.set_java_constraints(fetch="auto", vendor="zulu", version="21")
        scyjava.config.add_option("-Xmx16g")
        _ij = imagej.init(FIJI, mode="headless")
    return _ij


def _to_imp(B):
    """Binary z-y-x numpy -> 8-bit ImagePlus stack (object = 255)."""
    from scyjava import jimport
    ImagePlus = jimport("ij.ImagePlus")
    ImageStack = jimport("ij.ImageStack")
    ByteProcessor = jimport("ij.process.ByteProcessor")
    z, y, x = B.shape
    stack = ImageStack(x, y)
    data = (np.ascontiguousarray(B, dtype=np.uint8) * 255).astype(np.int8)
    for k in range(z):
        stack.addSlice(ByteProcessor(x, y, data[k].ravel().tolist()))
    return ImagePlus("input", stack)


def _from_imp(imp):
    stack = imp.getStack()
    out = np.empty((stack.getSize(), imp.getHeight(), imp.getWidth()), np.float32)
    for k in range(stack.getSize()):
        px = stack.getProcessor(k + 1).convertToFloatProcessor().getPixels()
        out[k] = np.asarray(px, dtype=np.float32).reshape(imp.getHeight(), imp.getWidth())
    return out


def fiji_localthickness(B, mask=True):
    """Dougherty & Kunzelmann via LocalThicknessWrapper (EDT -> ridge -> LT -> cleanup [-> mask])."""
    ij()
    from scyjava import jimport
    W = jimport("sc.fiji.localThickness.LocalThicknessWrapper")
    imp = _to_imp(B)
    w = W()
    w.setSilence(True)
    w.setShowOptions(False)
    w.threshold = 128
    w.maskThicknessMap = mask
    w.calibratePixels = False
    from methods import _timed
    res, t = _timed(w.processImage, imp)
    return _from_imp(res), t


def bonej_thickness(B):
    """BoneJ2 ThicknessWrapper (same algorithm + masking)."""
    ijx = ij()
    ds = ijx.py.to_dataset(np.ascontiguousarray(B, dtype=np.uint8) * 255, dim_order=["pln", "row", "col"])
    # BoneJ's anisotropy check NPEs on axes without a unit (AxisUtils.getAnisotropy).
    for i in range(ds.numDimensions()):
        ds.axis(i).setUnit("pixel")
    # BoneJ uses the image name as the results-table row label (SharedTable.add NPEs on null).
    ds.setName("input")
    from methods import _timed
    mod, t = _timed(lambda: ijx.command().run("org.bonej.wrapperPlugins.ThicknessWrapper", True,
                                              {"inputDataset": ds, "mapChoice": "Trabecular thickness",
                                               "showMaps": True, "maskArtefacts": True}).get())
    if mod.isCanceled():
        raise RuntimeError(f"BoneJ cancelled: {mod.getCancelReason()}")
    jmap = mod.getOutput("trabecularMap")
    if jmap is None:
        raise RuntimeError("BoneJ returned no trabecularMap")
    out = np.asarray(ijx.py.from_java(jmap), dtype=np.float32)
    return np.nan_to_num(out), t


def fast_thickmap(B, integer_radius=False):
    """Miettinen's Fast Thickmap plugin.

    The "Thickness map" command opens a GenericDialog in setup(), which silently
    does nothing in headless mode. We therefore replicate Thickness_Map_.run()
    step by step using the plugin's own static methods (FastThickmap_.jar v1.1).
    """
    ij()
    import tempfile
    from scyjava import jimport
    pkg = "fastthickmap."
    Image = jimport(pkg + "Image")
    SDM = jimport(pkg + "Squared_Distance_Map_")
    Ridge = jimport(pkg + "Squared_Distance_Map_To_Squared_Distance_Ridge_")
    Round = jimport(pkg + "Round_Squared_Distance_Ridge_")
    Radius = jimport(pkg + "Squared_Distance_Ridge_To_Squared_Radius_Map_")
    Final = jimport(pkg + "Squared_Radius_Map_To_Thickness_Map_")
    StackConverter = jimport("ij.process.StackConverter")
    FloatProcessor = jimport("ij.process.FloatProcessor")

    imp = _to_imp(B)
    StackConverter(imp).convertToGray32()
    img = Image(imp.getStack())
    out = imp.createEmptyStack()
    for _ in range(img.depth()):
        out.addSlice(FloatProcessor(img.width(), img.height()))
    out_img = Image(out)
    from methods import _timed

    def compute(tmp):
        SDM.squaredDistanceMap(img, 0)
        Ridge.danielsson(img, out_img)
        if integer_radius:
            Round.roundSquaredRidge(out_img)
        Radius.thickmap2(out_img, img, tmp)
        Final.finalizeThickmap(img)
    with tempfile.TemporaryDirectory() as tmp:
        _, t = _timed(compute, tmp)
    return _from_imp(imp), t
