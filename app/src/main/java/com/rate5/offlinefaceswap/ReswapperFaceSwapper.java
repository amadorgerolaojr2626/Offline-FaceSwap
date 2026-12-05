package com.rate5.offlinefaceswap;

import android.graphics.Bitmap;
import android.graphics.Color;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.io.IOException;
import java.nio.FloatBuffer;
import java.util.LinkedHashMap;
import java.util.Map;

/** ONNX inference adapter for somanchiu/ReSwapper 128x128 model. */
public final class ReswapperFaceSwapper {
    public static final int SIZE=128;
    private final OrtEnvironment env;
    private final OrtSession session;
    private final String targetName, sourceName, outputName;

    public ReswapperFaceSwapper(OrtEnvironment env, OrtSession session) throws IOException, OrtException {
        if (env==null || session==null) throw new IllegalArgumentException("ReSwapper runtime/session required.");
        this.env=env; this.session=session;
        if (session.getInputInfo().size()!=2 || session.getOutputInfo().isEmpty())
            throw new IOException("ReSwapper ONNX must expose two inputs and at least one output.");
        String first=null, second=null;
        for (String name:session.getInputInfo().keySet()) {
            if (first==null) first=name; else second=name;
        }
        String target=null, source=null;
        for (String name:session.getInputInfo().keySet()) {
            String lower=name.toLowerCase(java.util.Locale.ROOT);
            if (lower.contains("target")) target=name;
            if (lower.contains("source") || lower.contains("latent")) source=name;
        }
        targetName=target!=null?target:first;
        sourceName=source!=null?source:(targetName.equals(first)?second:first);
        outputName=session.getOutputNames().iterator().next();
    }

    /** Input face is aligned 128x128 RGB; source vector is ArcFace embedding projected by EMAP. */
    public Bitmap swap(Bitmap alignedTarget, float[] sourceLatent) throws IOException, OrtException {
        if (alignedTarget==null || alignedTarget.isRecycled() || alignedTarget.getWidth()!=SIZE || alignedTarget.getHeight()!=SIZE)
            throw new IOException("ReSwapper requires a 128x128 aligned target face.");
        if (sourceLatent==null || sourceLatent.length!=512) throw new IOException("ReSwapper requires a 512D source latent.");
        int[] pixels=new int[SIZE*SIZE];
        alignedTarget.getPixels(pixels,0,SIZE,0,0,SIZE,SIZE);
        float[] image=new float[3*SIZE*SIZE];
        int plane=SIZE*SIZE;
        for(int i=0;i<pixels.length;i++){
            int c=pixels[i];
            image[i]=((c>>>16)&255)/255f;
            image[plane+i]=((c>>>8)&255)/255f;
            image[2*plane+i]=(c&255)/255f;
        }
        Map<String,OnnxTensor> inputs=new LinkedHashMap<>();
        try(OnnxTensor target=OnnxTensor.createTensor(env,FloatBuffer.wrap(image),new long[]{1,3,SIZE,SIZE});
            OnnxTensor source=OnnxTensor.createTensor(env,FloatBuffer.wrap(sourceLatent),new long[]{1,512})) {
            inputs.put(targetName,target); inputs.put(sourceName,source);
            try(OrtSession.Result result=session.run(inputs)){
                Object raw=result.get(outputName).get().getValue();
                if(!(raw instanceof float[][][][])) throw new IOException("ReSwapper output is not a 4D float tensor.");
                float[][][][] batch=(float[][][][])raw;
                if(batch.length!=1 || batch[0].length!=3 || batch[0][0].length!=SIZE || batch[0][0][0].length!=SIZE)
                    throw new IOException("ReSwapper output must be [1,3,128,128].");
                Bitmap out=Bitmap.createBitmap(SIZE,SIZE,Bitmap.Config.ARGB_8888);
                int[] outPixels=new int[SIZE*SIZE];
                for(int y=0;y<SIZE;y++) for(int x=0;x<SIZE;x++){
                    int r=toByte(batch[0][0][y][x]), g=toByte(batch[0][1][y][x]), b=toByte(batch[0][2][y][x]);
                    outPixels[y*SIZE+x]=Color.rgb(r,g,b);
                }
                out.setPixels(outPixels,0,SIZE,0,0,SIZE,SIZE);
                return out;
            }
        }
    }

    private static int toByte(float v) {
        if(!Float.isFinite(v)) return 0;
        return Math.max(0,Math.min(255,Math.round(v*255f)));
    }
}
