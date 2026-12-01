#!/usr/bin/php
<?php
include 'vendor/autoload.php';
$model = $argv[2] ?? exit("model not specified\n");
$body = [
    'model' => $model,
    'input' => [],
];
$chunkSize = 10000;
$results = [];
$stats = [];
$sources = [];
$size = 0;
foreach (glob($argv[1]) as $n => $i) {
    echo $i . "\n";
    $input = file_get_contents($i);
    $inputSize = strlen($input);
    if ($size + $inputSize > $chunkSize) {
        processChunk($body, $sources, $model);
        $body['input'] = [];
        $sources = [];
    }
    $body['input'][] = $input;
    $sources[] = basename($i);
}
processChunk($body, $sources, $model);

$outpath = "emb_" . dirname($argv[1]) . "_" . $model . ".json";
file_put_contents($outpath, json_encode($results));
echo "$outpath written\n";
$outpath = "emb_" . dirname($argv[1]) . "_" . $model . "_stats.json";
file_put_contents($outpath, json_encode($stats));

function processChunk($body, $sources, $model) {
    global $results, $stats;
    static $client = new GuzzleHttp\Client();
    static $headers = [
        'Authorization' => 'Bearer ' . getenv('DHINFRA_API_KEY'),
        'Content-Type'  => 'application/json',
    ];
    static $endpoint = 'https://api.dhinfra.uni-graz.at/v1/embeddings';
    
    while (true) {
        $t = microtime(true);
        try {
            $response = $client->request('POST', $endpoint, ['body' => json_encode($body), 'headers' => $headers]);
            $t = microtime(true) - $t;
            $response = json_decode($response->getBody());
            foreach ($response->data as $n => $i) {
                $results[$sources[$i->index]] = [
                    'model'     => $model,
                    'embedding' => $i->embedding,
                ];
            }
            $stats[] = [
                'usage'   => $response->usage,
                'sources' => $sources,
            ];
            break;
        } catch (Exception $e) {
            if (str_contains($e->getMessage(), "Slow down and retry")) {
                echo "sleeping\n";
                sleep(1);
            } else {
                echo "    failed with " . $e->getMessage() . "\n";
                break;
            }
        }
    }

}
