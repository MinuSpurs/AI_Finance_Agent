# # Flask API 실행 파일 
from flask import Flask, request, jsonify, Response
from question import run_and_capture
import json

app = Flask(__name__)

@app.route("/agent", methods=["GET"])
def handle_query():
    question = request.args.get("question", "")
    # api_key = request.headers.get("Authorization", "")
    api_key = request.headers.get("Authorization")
    if not api_key:
        return jsonify({"answer": "API KEY가 누락되었습니다."})

    request_id = request.headers.get("X-NCP-CLOVASTUDIO-REQUEST-ID")

    if not api_key.startswith("Bearer "):
        api_key = f"Bearer {api_key}"

    if not question:
        return jsonify({"answer": "질문이 비어 있습니다."})
    if not api_key or not request_id:
        return jsonify({"answer": "API KEY 또는 REQUEST ID가 누락되었습니다."})

    try:
        response = run_and_capture(question, api_key, request_id)
        # return jsonify({"answer": response})
        return Response(
            json.dumps({"answer": response}, ensure_ascii=False),
            content_type="application/json; charset=utf-8"
        )
    except Exception as e:
        return jsonify({"answer": f"오류 발생: {str(e)}"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)

