// Host only the offline codec bundle. No script loader, DOM, network or OS module.
#include <jni.h>
#include <string.h>
#include "quickjs.h"

typedef struct { JNIEnv *env; jobject owner; } Host;

static JSValue read_slice(JSContext *ctx, JSValueConst self, int argc, JSValueConst *args) {
    Host *host = JS_GetContextOpaque(ctx);
    JNIEnv *env = host->env;
    int32_t index, length;
    int64_t start;
    if (argc != 3 || JS_ToInt32(ctx,&index,args[0]) || JS_ToInt64(ctx,&start,args[1]) ||
        JS_ToInt32(ctx,&length,args[2]) || start < 0 || length < 0 || length > 100*1024*1024)
        return JS_ThrowRangeError(ctx,"Invalid file range");
    jclass cls = (*env)->GetObjectClass(env,host->owner);
    jmethodID method = (*env)->GetMethodID(env,cls,"read","(IJI)[B");
    (*env)->DeleteLocalRef(env,cls);
    jbyteArray bytes = (*env)->CallObjectMethod(env,host->owner,method,index,(jlong)start,length);
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
        return JS_ThrowInternalError(ctx,"Cannot read that range from the selected file");
    }
    jbyte *buf = (*env)->GetByteArrayElements(env,bytes,NULL);
    if (!buf) return JS_ThrowOutOfMemory(ctx);
    JSValue result = JS_NewArrayBufferCopy(ctx,(uint8_t *)buf,length);
    (*env)->ReleaseByteArrayElements(env,bytes,buf,JNI_ABORT);
    (*env)->DeleteLocalRef(env,bytes);
    return result;
}

static JSValue encode(JSContext *ctx, JSValueConst self, int argc, JSValueConst *args) {
    size_t n;
    const char *str = JS_ToCStringLen(ctx,&n,args[0]);
    if (!str) return JS_EXCEPTION;
    JSValue result = JS_NewArrayBufferCopy(ctx,(const uint8_t *)str,n);
    JS_FreeCString(ctx,str);
    return result;
}

static JSValue decode(JSContext *ctx, JSValueConst self, int argc, JSValueConst *args) {
    size_t n;
    uint8_t *buf = JS_GetArrayBuffer(ctx,&n,args[0]);
    if (!buf && n) return JS_EXCEPTION;
    JSValue text = JS_NewStringLen(ctx,(const char *)buf,n);
    if (JS_ToBool(ctx,args[1])) {
        size_t len;
        const char *check = JS_ToCStringLen(ctx,&len,text);
        int valid = check && len == n && (!n || !memcmp(check,buf,n));
        JS_FreeCString(ctx,check);
        if (!valid) {
            JS_FreeValue(ctx,text);
            return JS_ThrowTypeError(ctx,"Invalid UTF-8");
        }
    }
    return text;
}

static JSValue output(JSContext *ctx, JSValueConst self, int argc, JSValueConst *args) {
    Host *host = JS_GetContextOpaque(ctx);
    JNIEnv *env = host->env;
    size_t n;
    uint8_t *buf = JS_GetArrayBuffer(ctx,&n,args[0]);
    if (!buf || n > 100*1024*1024) return JS_ThrowRangeError(ctx,"Copy exceeds mobile memory limit");
    jbyteArray out = (*env)->NewByteArray(env,n);
    if (!out) return JS_ThrowOutOfMemory(ctx);
    (*env)->SetByteArrayRegion(env,out,0,n,(jbyte *)buf);
    jclass cls = (*env)->GetObjectClass(env,host->owner);
    (*env)->SetObjectField(env,host->owner,(*env)->GetFieldID(env,cls,"output","[B"),out);
    (*env)->DeleteLocalRef(env,cls);
    (*env)->DeleteLocalRef(env,out);
    return JS_UNDEFINED;
}

static void fail(JNIEnv *env, JSContext *ctx, JSValue error) {
    const char *message = JS_ToCString(ctx,error);
    if (!(*env)->ExceptionCheck(env))
        (*env)->ThrowNew(env,(*env)->FindClass(env,"java/io/IOException"),message ? message : "Codec error");
    JS_FreeCString(ctx,message);
    JS_FreeValue(ctx,error);
}

JNIEXPORT void JNICALL Java_org_weightlab_Engine_destroy(JNIEnv *env,jobject owner,jlong handle) {
    JSContext *ctx = (JSContext *)handle;
    if (ctx) {
        JSRuntime *rt = JS_GetRuntime(ctx);
        JS_FreeContext(ctx);
        JS_FreeRuntime(rt);
    }
}

JNIEXPORT jlong JNICALL Java_org_weightlab_Engine_create(JNIEnv *env,jobject owner,jbyteArray bundle) {
    JSRuntime *rt = JS_NewRuntime();
    if (!rt) return 0;
    JS_SetMemoryLimit(rt,256*1024*1024);
    JS_SetMaxStackSize(rt,512*1024);
    JSContext *ctx = JS_NewContext(rt);
    if (!ctx) { JS_FreeRuntime(rt); return 0; }
    JSValue global = JS_GetGlobalObject(ctx);
    JS_SetPropertyStr(ctx,global,"readSlice",JS_NewCFunction(ctx,read_slice,"readSlice",3));
    JS_SetPropertyStr(ctx,global,"saveBytes",JS_NewCFunction(ctx,output,"saveBytes",1));
    JS_SetPropertyStr(ctx,global,"encodeUtf8",JS_NewCFunction(ctx,encode,"encodeUtf8",1));
    JS_SetPropertyStr(ctx,global,"decodeUtf8",JS_NewCFunction(ctx,decode,"decodeUtf8",2));
    JS_FreeValue(ctx,global);
    // The bundle is NUL-terminated by the build.
    jsize size = (*env)->GetArrayLength(env,bundle);
    jbyte *src = (*env)->GetByteArrayElements(env,bundle,NULL);
    JSValue result = JS_Eval(ctx,(const char *)src,size-1,"codec.js",JS_EVAL_TYPE_GLOBAL);
    (*env)->ReleaseByteArrayElements(env,bundle,src,JNI_ABORT);
    if (JS_IsException(result)) {
        fail(env,ctx,JS_GetException(ctx));
        Java_org_weightlab_Engine_destroy(env,owner,(jlong)ctx);
        return 0;
    }
    JS_FreeValue(ctx,result);
    return (jlong)ctx;
}

JNIEXPORT jbyteArray JNICALL Java_org_weightlab_Engine_run(JNIEnv *env,jobject owner,jlong handle,jbyteArray request) {
    JSContext *ctx = (JSContext *)handle;
    Host host = {env,owner};
    JS_SetContextOpaque(ctx,&host);
    JSValue global = JS_GetGlobalObject(ctx);
    JSValue fn = JS_GetPropertyStr(ctx,global,"dispatch");
    jbyte *buf = (*env)->GetByteArrayElements(env,request,NULL);
    JSValue arg = JS_NewStringLen(ctx,(const char *)buf,(*env)->GetArrayLength(env,request));
    (*env)->ReleaseByteArrayElements(env,request,buf,JNI_ABORT);
    JSValue promise = JS_Call(ctx,fn,global,1,&arg);
    JS_FreeValue(ctx,arg);
    JS_FreeValue(ctx,fn);
    JS_FreeValue(ctx,global);
    JSContext *job;
    jbyteArray result = NULL;
    while (JS_ExecutePendingJob(JS_GetRuntime(ctx),&job) > 0) {}
    if (JS_IsException(promise)) fail(env,ctx,JS_GetException(ctx));
    else if (JS_PromiseState(ctx,promise) == JS_PROMISE_REJECTED) fail(env,ctx,JS_PromiseResult(ctx,promise));
    else if (JS_PromiseState(ctx,promise) == JS_PROMISE_FULFILLED) {
        JSValue value = JS_PromiseResult(ctx,promise);
        size_t len;
        const char *str = JS_ToCStringLen(ctx,&len,value);
        if (str) {
            result = (*env)->NewByteArray(env,len);
            if (result) (*env)->SetByteArrayRegion(env,result,0,len,(const jbyte *)str);
            JS_FreeCString(ctx,str);
        }
        JS_FreeValue(ctx,value);
    }
    JS_FreeValue(ctx,promise);
    JS_SetContextOpaque(ctx,NULL);
    return result;
}
