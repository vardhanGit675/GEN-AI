function appendMessage(who, text){
  const msgBox = document.getElementById('messages');
  const el = document.createElement('div');
  el.className = who === 'user' ? 'text-end mb-2' : 'text-start mb-2';
  el.innerHTML = '<div class="d-inline-block p-2 rounded ' + 
                  (who==='user' ? 'bg-primary text-white' : 'bg-light')
                  + '">' + text + '</div>';
  msgBox.appendChild(el);
  msgBox.scrollTop = msgBox.scrollHeight;
}

