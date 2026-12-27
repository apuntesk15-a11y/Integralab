const CACHE='integralab-v20261227-2';
const PREFIX='integralab-';
self.addEventListener('install',event=>event.waitUntil(self.skipWaiting()));
self.addEventListener('activate',event=>event.waitUntil((async()=>{
 for(const key of await caches.keys())if(key.toLowerCase().startsWith(PREFIX)&&key!==CACHE)await caches.delete(key);
 await self.clients.claim();
})()));
self.addEventListener('fetch',event=>{
 const request=event.request;
 if(request.method!=='GET'||request.mode!=='navigate'||new URL(request.url).origin!==self.location.origin)return;
 event.respondWith((async()=>{
  const cache=await caches.open(CACHE);
  try{const response=await fetch(request,{cache:'no-store'});if(response.ok)await cache.put(request,response.clone());return response;}
  catch(e){return (await cache.match(request,{ignoreSearch:true}))||new Response('Sin conexión. Vuelve a intentarlo cuando tengas Internet.',{status:503,headers:{'Content-Type':'text/plain; charset=utf-8'}});}
 })());
});
