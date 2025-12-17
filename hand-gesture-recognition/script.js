// 初始化变量
let video = document.getElementById('video');
let canvas = document.getElementById('canvas');
let ctx = canvas.getContext('2d');
let gestureResult = document.getElementById('gesture-result');
let confidenceText = document.getElementById('confidence');
let startBtn = document.getElementById('start-btn');
let trainBtn = document.getElementById('train-btn');
let saveModelBtn = document.getElementById('save-model-btn');

let hands = null;
let model = null;
let isPredicting = false;
let gestureLabels = ['Thumbs Up', 'Victory', 'OK', 'Fist', 'Open Palm'];

// 1. 初始化摄像头
async function initCamera() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: true });
        video.srcObject = stream;
        startBtn.disabled = true;
        trainBtn.disabled = false;
        saveModelBtn.disabled = false;
        console.log('摄像头启动成功');
    } catch (err) {
        alert('无法访问摄像头：' + err);
    }
}

// 2. 初始化MediaPipe Hands
function initMediaPipe() {
    hands = new Hands({
        locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
    });

    hands.setOptions({
        maxNumHands: 1,
        modelComplexity: 1,
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5
    });

    hands.onResults(onHandResults);
}

// 3. 处理手部检测结果
function onHandResults(results) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(results.image, 0, 0, canvas.width, canvas.height);

    if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
        const landmarks = results.multiHandLandmarks[0];
        drawLandmarks(landmarks);
        if (model && isPredicting) {
            predictGesture(landmarks);
        }
    }
}

// 4. 绘制手部关键点
function drawLandmarks(landmarks) {
    ctx.fillStyle = '#00ff00';
    for (let landmark of landmarks) {
        const x = landmark.x * canvas.width;
        const y = landmark.y * canvas.height;
        ctx.beginPath();
        ctx.arc(x, y, 5, 0, 2 * Math.PI);
        ctx.fill();
    }
}

// 5. 加载或构建TensorFlow.js模型
async function loadModel() {
    // 此处可以加载预训练模型，或构建一个新模型
    model = tf.sequential();
    model.add(tf.layers.dense({ units: 64, activation: 'relu', inputShape: [63] })); // 21个关键点 * 3坐标
    model.add(tf.layers.dense({ units: 32, activation: 'relu' }));
    model.add(tf.layers.dense({ units: gestureLabels.length, activation: 'softmax' }));

    model.compile({
        optimizer: 'adam',
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy']
    });

    console.log('模型构建完成');
}

// 6. 手势预测
function predictGesture(landmarks) {
    const input = [];
    for (let lm of landmarks) {
        input.push(lm.x, lm.y, lm.z);
    }
    const tensor = tf.tensor2d([input]);
    const prediction = model.predict(tensor);
    const scores = prediction.dataSync();
    const maxIndex = scores.indexOf(Math.max(...scores));
    const confidence = scores[maxIndex];

    gestureResult.textContent = gestureLabels[maxIndex];
    confidenceText.textContent = confidence.toFixed(4);

    tensor.dispose();
    prediction.dispose();
}

// 7. 训练手势（示例）
async function trainGesture(labelIndex) {
    // 此处可以扩展为收集多帧数据并训练
    alert(`开始收集手势数据：${gestureLabels[labelIndex]}`);
    // 实际项目中应收集多组landmarks数据，并调用model.fit()
}

// 8. 保存模型
function saveModel() {
    model.save('downloads://hand-gesture-model');
}

// 9. 启动预测循环
function startPrediction() {
    isPredicting = true;
    console.log('开始实时识别');
}

// 事件绑定
startBtn.addEventListener('click', async () => {
    await initCamera();
    initMediaPipe();
    await loadModel();
    startPrediction();
    setInterval(() => {
        if (video.readyState === video.HAVE_ENOUGH_DATA) {
            hands.send({ image: video });
        }
    }, 100);
});

trainBtn.addEventListener('click', () => {
    // 这里可以扩展为UI选择手势标签
    trainGesture(0);
});

saveModelBtn.addEventListener('click', saveModel);