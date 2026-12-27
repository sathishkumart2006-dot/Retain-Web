"""Run directly with python test_app.py. Uses a temporary database."""
import os
import secrets
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as tmp:
    os.environ.update(
        DATABASE_PATH=str(Path(tmp)/'test.db'),
        SECRET_KEY=secrets.token_hex(32),
        RETAIN_PASSWORD=secrets.token_hex(20),
    )
    from application import app, schema
    client=app.test_client()
    client.environ_base['wsgi.url_scheme']='https'
    assert client.get('/api/data').status_code==401
    client.post('/login',data={'password':os.environ['RETAIN_PASSWORD']},base_url='https://localhost')
    def call(action,payload):
        return client.post('/api/'+action,json=payload,base_url='https://localhost')
    samples=client.get('/api/data',base_url='https://localhost').json['samples']
    for sample in samples:
        data=dict(id='TEST-001',status='Pending',values={k:sample[k] for k in schema})
        assert abs(call('score',data).json['risk']-sample['HGB'])<1e-10
        assert call('save',data).status_code==200
        assert call('save',data).status_code==409
        data.update(edit=True,status='Retained')
        assert call('save',data).json['status']=='Retained'
        data['values']['Customer_Age']=-1
        assert call('save',data).status_code==400
        assert call('delete',data).json['ok']
    print('Authentication, scoring, saving, duplicate protection, editing, validation and deletion passed.')
