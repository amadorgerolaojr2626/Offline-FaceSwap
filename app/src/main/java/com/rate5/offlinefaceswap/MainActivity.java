package com.rate5.offlinefaceswap;

import android.app.Activity;
import android.content.*;
import android.graphics.*;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.view.*;
import android.widget.*;
import java.io.*;
import java.text.SimpleDateFormat;
import java.util.*;
import java.util.concurrent.*;
import ai.onnxruntime.*;

public class MainActivity extends Activity {
 private static final int SRC=10,TGT=11,VID=12;
 private Uri source,target,video;
 private Bitmap result;
 private ImageView sourceView,targetView,resultView;
 private TextView sourceLabel,targetLabel,videoLabel,modelLabel,progressLabel,resultLabel,logsView;
 private CheckBox consent;
 private Button install,detect,sourceFace,targetFace,swap,save;
 private ProgressBar progress;
 private final ExecutorService worker=Executors.newSingleThreadExecutor();
 private final List<String> logs=new ArrayList<>();
 private volatile boolean busy=false,cancelled=false;
 private boolean modelsReady=false;

 @Override public void onCreate(Bundle b){super.onCreate(b); buildUi(); log("FaceSwap Studio opened.");}
 private void buildUi(){
  ScrollView scroll=new ScrollView(this); LinearLayout p=new LinearLayout(this);
  p.setOrientation(1);p.setPadding(dp(20),dp(22),dp(20),dp(28));p.setBackgroundColor(0xfffafafa);scroll.addView(p);
  TextView title=txt("FaceSwap Studio",28,0xff666666);title.setGravity(Gravity.CENTER);p.addView(title,lp());
  TextView sub=txt("On-device face processing • Local files stay on this device",13,0xff777777);sub.setGravity(Gravity.CENTER);p.addView(sub,lp());
  consent=new CheckBox(this);consent.setText("I have permission from everyone whose face appears in both images or video.");p.addView(consent,lp());
  heading(p,"1. Source face");sourceView=preview(p);sourceLabel=status(p,"No source image selected.");button(p,"CHOOSE SOURCE IMAGE",v->pick(SRC,"image/*"));
  heading(p,"2. Target image");targetView=preview(p);targetLabel=status(p,"No target image selected.");button(p,"CHOOSE TARGET IMAGE",v->pick(TGT,"image/*"));
  videoLabel=status(p,"No target video selected.");button(p,"CHOOSE TARGET MP4 VIDEO",v->pick(VID,"video/*"));
  Button a=button(p,"ANALYZE FIRST 2 SECONDS (720P, 5 FPS)",v->inactive("Video analysis is not connected in this build."));
  Button f=button(p,"SWAP SELECTED FIRST VIDEO FRAME",v->inactive("Video frame preview is not connected yet."));
  Button e=button(p,"EXPORT 2-SECOND TEST MP4 (5 FPS, SILENT)",v->inactive("Video export is not enabled until frame analysis is validated."));
  a.setEnabled(false);f.setEnabled(false);e.setEnabled(false);
  heading(p,"3. Install face models");
  install=button(p,"INSTALL ALL REQUIRED MODELS",v->installModels());
  modelLabel=status(p,"Not installed");
  TextView info=txt("Current engine components: YuNet detector, ArcFace identity recognizer, GHOST face swapper, and optional 2DFAN4 68-point landmarks. The ReSwapper adapter is not connected to the active pipeline yet.",12,0xff777777);p.addView(info,lp());
  button(p,"REQUIRED: YUNET FACE DETECTOR",v->inactive("Installed through the required model setup."));
  button(p,"REQUIRED: ARCFACE RECOGNIZER",v->inactive("Installed through the required model setup."));
  button(p,"REQUIRED: GHOST FACE SWAPPER",v->inactive("Installed through the required model setup."));
  button(p,"OPTIONAL: 2DFAN4 68-POINT LANDMARK MODEL",v->inactive("Installed with the current model bundle."));
  heading(p,"4. Face selection and swap");
  detect=button(p,"DETECT FACES",v->inactive("Current pipeline detects faces during swapping and uses the highest-confidence face."));
  sourceFace=button(p,"SELECT SOURCE FACE",v->inactive("Current source pipeline uses the selected source image face."));
  targetFace=button(p,"SELECT TARGET FACE",v->inactive("Current pipeline uses the highest-confidence target face."));
  swap=button(p,"SWAP SELECTED FACES",v->runSwap());
  detect.setEnabled(false);sourceFace.setEnabled(false);targetFace.setEnabled(false);swap.setEnabled(false);
  progress=new ProgressBar(this,null,android.R.attr.progressBarStyleHorizontal);progress.setMax(100);progress.setVisibility(View.GONE);p.addView(progress,lp());
  progressLabel=status(p,"Select both images, acknowledge permission, and install the required models.");
  heading(p,"5. Result");resultView=preview(p);resultLabel=status(p,"No result yet.");
  save=button(p,"SAVE RESULT IMAGE",v->saveResult());save.setEnabled(false);
  heading(p,"6. Diagnostic logs");p.addView(txt("Recent app events and error details. Logs remain on this screen until it closes.",13,0xff777777),lp());
  logsView=txt("No diagnostic events yet.",12,0xff777777);logsView.setBackgroundColor(0xffeeeeee);logsView.setPadding(dp(12),dp(12),dp(12),dp(12));p.addView(logsView,lp());
  button(p,"COPY DIAGNOSTIC LOGS",v->copyLogs());
  TextView privacy=txt("Privacy: images are selected through Android's document picker and processed locally. This app does not upload your photos. Use only consensual, non-explicit face swaps.",12,0xff777777);privacy.setPadding(0,dp(24),0,0);p.addView(privacy,lp());
  setContentView(scroll);
 }
 private void pick(int code,String type){Intent i=new Intent(Intent.ACTION_OPEN_DOCUMENT);i.addCategory(Intent.CATEGORY_OPENABLE);i.setType(type);i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION|Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);startActivityForResult(i,code);}
 @Override protected void onActivityResult(int r,int c,Intent d){super.onActivityResult(r,c,d);if(c!=RESULT_OK||d==null||d.getData()==null)return;Uri u=d.getData();try{getContentResolver().takePersistableUriPermission(u,Intent.FLAG_GRANT_READ_URI_PERMISSION);}catch(Exception ignored){}
  if(r==SRC){source=u;sourceLabel.setText("Source image selected.");loadPreview(u,sourceView);}else if(r==TGT){target=u;targetLabel.setText("Target image selected.");loadPreview(u,targetView);}else{video=u;videoLabel.setText("Target MP4 selected. Video controls are not active in this build.");}refresh();log("Selected "+(r==VID?"target video":"image")+".");
 }
 private void loadPreview(Uri u,ImageView v){worker.execute(()->{try{Bitmap b=decode(u,1000);runOnUiThread(()->v.setImageBitmap(b));}catch(Exception e){log("Preview failed: "+e.getMessage());}});}
 private void installModels(){if(busy)return;setBusy(true,"Installing and validating models…",0);worker.execute(()->{try{ModelInstaller.install(this,new ModelInstaller.ProgressListener(){String last="";public void onProgress(String n,long d,long t){int pc=t>0?(int)Math.min(100,d*100/t):0;if(!n.equals(last)||pc==100||pc%10==0){last=n;progressMsg("Installing "+n+" • "+pc+"%",pc);}}public boolean isCancelled(){return cancelled||isFinishing();}});modelsReady=true;log("All model files passed SHA-256 validation.");runOnUiThread(()->{modelLabel.setText("Installed and validated.");progressLabel.setText("Models ready.");setBusy(false,"",100);});}catch(Exception ex){log("Model install failed: "+ex.getMessage());runOnUiThread(()->{modelLabel.setText("Install failed: "+ex.getMessage());setBusy(false,"Model installation failed.",0);});}});}
 private void runSwap(){if(busy||!modelsReady||source==null||target==null||!consent.isChecked())return;setBusy(true,"Preparing source identity…",0);worker.execute(()->{Bitmap s=null,t=null,o=null;try{s=decode(source,1800);t=decode(target,1800);try(FaceSwapEngine engine=FaceSwapEngine.open(getApplicationContext())){progressMsg("Analyzing source face…",20);float[] id=engine.prepareSource(s);progressMsg("Detecting target and compositing face…",60);o=engine.swapImage(t,id);}final Bitmap done=o;o=null;runOnUiThread(()->{if(result!=null&&!result.isRecycled())result.recycle();result=done;resultView.setImageBitmap(done);resultLabel.setText("Image swap completed. Inspect eyes, nose, cheeks, and face edges.");save.setEnabled(true);log("Still image swap completed.");setBusy(false,"Image swap complete.",100);});}catch(Exception ex){log("Swap failed: "+ex.getMessage());runOnUiThread(()->setBusy(false,"Swap failed: "+ex.getMessage(),0));}finally{if(s!=null&&!s.isRecycled())s.recycle();if(t!=null&&!t.isRecycled())t.recycle();if(o!=null&&!o.isRecycled())o.recycle();}});}
 private Bitmap decode(Uri u,int max)throws IOException{BitmapFactory.Options b=new BitmapFactory.Options();b.inJustDecodeBounds=true;try(InputStream in=getContentResolver().openInputStream(u)){if(in==null)throw new IOException("Cannot open image.");BitmapFactory.decodeStream(in,null,b);}int sample=1;while(Math.max(b.outWidth,b.outHeight)/sample>max)sample*=2;BitmapFactory.Options o=new BitmapFactory.Options();o.inSampleSize=sample;try(InputStream in=getContentResolver().openInputStream(u)){if(in==null)throw new IOException("Cannot reopen image.");return BitmapFactory.decodeStream(in,null,o);}}
 private void saveResult(){if(result==null||result.isRecycled())return;try{String n="FaceSwap_"+new SimpleDateFormat("yyyyMMdd_HHmmss",Locale.US).format(new Date())+".png";ContentValues v=new ContentValues();v.put(MediaStore.Images.Media.DISPLAY_NAME,n);v.put(MediaStore.Images.Media.MIME_TYPE,"image/png");v.put(MediaStore.Images.Media.RELATIVE_PATH,"Pictures/FaceSwapStudio");Uri u=getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI,v);if(u==null)throw new IOException("Could not create gallery file.");try(OutputStream out=getContentResolver().openOutputStream(u)){if(out==null||!result.compress(Bitmap.CompressFormat.PNG,100,out))throw new IOException("Image save failed.");}resultLabel.setText("Saved to Pictures/FaceSwapStudio.");log("Result saved to Gallery.");}catch(Exception ex){resultLabel.setText("Save failed: "+ex.getMessage());log("Save failed: "+ex.getMessage());}}
 private void progressMsg(String s,int pc){runOnUiThread(()->{progress.setVisibility(View.VISIBLE);progress.setProgress(pc);progressLabel.setText(s);});}
 private void setBusy(boolean b,String msg,int pc){busy=b;runOnUiThread(()->{progress.setVisibility(b?View.VISIBLE:View.GONE);progress.setProgress(pc);if(msg!=null&&!msg.isEmpty())progressLabel.setText(msg);refresh();});}
 private void refresh(){if(swap==null)return;boolean ready=!busy&&modelsReady&&source!=null&&target!=null&&consent.isChecked();swap.setEnabled(ready);detect.setEnabled(!busy&&modelsReady&&target!=null);sourceFace.setEnabled(!busy&&modelsReady&&source!=null);targetFace.setEnabled(!busy&&modelsReady&&target!=null);install.setEnabled(!busy);}
 private void inactive(String s){Toast.makeText(this,s,Toast.LENGTH_LONG).show();log(s);}
 private void log(String s){synchronized(logs){logs.add(new SimpleDateFormat("HH:mm:ss",Locale.US).format(new Date())+"  "+s);while(logs.size()>80)logs.remove(0);String all=String.join("\n",logs);runOnUiThread(()->{if(logsView!=null)logsView.setText(all);});}}
 private void copyLogs(){android.content.ClipboardManager cm=(android.content.ClipboardManager)getSystemService(CLIPBOARD_SERVICE);synchronized(logs){cm.setPrimaryClip(ClipData.newPlainText("FaceSwap logs",String.join("\n",logs)));}Toast.makeText(this,"Diagnostic logs copied.",Toast.LENGTH_SHORT).show();}
 private void heading(LinearLayout p,String s){TextView v=txt(s,19,0xff666666);v.setPadding(0,dp(22),0,dp(10));p.addView(v,lp());}
 private TextView status(LinearLayout p,String s){TextView v=txt(s,13,0xff777777);v.setPadding(0,dp(7),0,dp(8));p.addView(v,lp());return v;}
 private ImageView preview(LinearLayout p){ImageView v=new ImageView(this);v.setBackgroundColor(0xffeeeeee);v.setScaleType(ImageView.ScaleType.FIT_CENTER);LinearLayout.LayoutParams q=lp();q.height=dp(210);p.addView(v,q);return v;}
 private Button button(LinearLayout p,String s,View.OnClickListener l){Button b=new Button(this);b.setText(s);b.setAllCaps(false);b.setOnClickListener(l);LinearLayout.LayoutParams q=lp();q.setMargins(dp(4),dp(5),dp(4),dp(7));p.addView(b,q);return b;}
 private TextView txt(String s,int z,int color){TextView t=new TextView(this);t.setText(s);t.setTextSize(z);t.setTextColor(color);return t;}
 private LinearLayout.LayoutParams lp(){return new LinearLayout.LayoutParams(-1,-2);}
 private int dp(int x){return Math.round(x*getResources().getDisplayMetrics().density);}
 @Override protected void onDestroy(){cancelled=true;worker.shutdownNow();if(result!=null&&!result.isRecycled())result.recycle();super.onDestroy();}
}